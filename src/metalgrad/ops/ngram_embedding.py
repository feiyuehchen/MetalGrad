"""Hashed n-gram embedding (Qwen4's per-layer n-gram embedding lookup).

Every position looks up ``heads`` rows of one large table and
concatenates them. The row for head ``h`` of the n-gram ending at
position ``t`` is::

    mixed = tok[t] * m[0]  ^  tok[t-1] * m[1]  ^ ... ^  tok[t-n+1] * m[n-1]    (64-bit)
    row   = mixed mod size[h] + offset[h]

with ``n = 2 .. ngram_size`` and ``heads_per_ngram`` heads for each n;
every head has its own prime ``size`` and the heads tile the table one
after another. A context token that lies at or before the previous
``eos`` (or before the start of the sequence) is replaced by ``eos``,
so n-grams never span two documents.

`NGramHash` builds the constants exactly as the reference implementation
does (`transformers` `Qwen4MoeTextNGramEmbedding`): odd 64-bit
multipliers from a splitmix64 stream, and the primes that follow
``vocab_size_base``.

Two Metal kernels: `ngram_ids` (the 64-bit hash, one thread per position
and n-gram order; the modulus is folded in 32-bit steps when the head
sizes allow) and the fused lookup inside `ngram_embedding` (hash + copy of
the row in one pass, no index tensor). The backward of the lookup is a
scatter-add of the cotangent into the table through `mx` indexing.

Decoding in steps: pass the previous ``ngram_size - 1`` tokens as
``context``. Several sequences packed into one row: pass ``seq_idx``
(one id per position); a change of id starts a new document, as an
``eos`` does.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from metalgrad.differentiable import differentiable

_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(v: int) -> int:
    v = (v + _GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _M1) & _MASK64
    v = ((v ^ (v >> 27)) * _M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def _nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


@dataclass(frozen=True)
class NGramHash:
    """Constants of one n-gram embedding layer."""
    ngram_size: int
    heads_per_ngram: int
    eos_token_id: int
    multipliers: tuple          # ngram_size odd integers < 2**63 / vocab_size
    head_sizes: tuple           # one prime per head
    head_offsets: tuple         # first table row of each head

    @classmethod
    def build(cls, *, vocab_size: int, ngram_size: int, heads_per_ngram: int,
              vocab_size_base: int, eos_token_id: int, seed: int = 1234,
              layer_index: int = 0) -> NGramHash:
        limit = ((1 << 63) - 1) // max(vocab_size, 1)
        half = max(1, limit // 2)
        base_seed = seed + _PRIME_1 * layer_index
        mult = tuple(
            2 * (_splitmix64((base_seed + _GAMMA * (i + 1)) & _MASK64) % half) + 1
            for i in range(ngram_size))
        heads = (ngram_size - 1) * heads_per_ngram
        sizes, offsets, total = [], [], 0
        for h in range(heads):
            size = _nth_prime_after(vocab_size_base - 1, layer_index * heads + h + 1)
            sizes.append(size)
            offsets.append(total)
            total += size
        return cls(ngram_size, heads_per_ngram, eos_token_id, mult, tuple(sizes), tuple(offsets))

    @property
    def heads(self) -> int:
        return len(self.head_sizes)

    @property
    def total_rows(self) -> int:
        return self.head_offsets[-1] + self.head_sizes[-1]

    def table_rows(self, divisible_by: int = 1) -> int:
        """Table length, rounded up as the reference pads it."""
        return math.ceil(self.total_rows / divisible_by) * divisible_by

    def _arrays(self):
        m = np.asarray(self.multipliers, dtype=np.uint64)
        return (mx.array((m & 0xFFFFFFFF).astype(np.uint32)),
                mx.array((m >> 32).astype(np.uint32)),
                mx.array(np.asarray(self.head_sizes, dtype=np.int32)),
                mx.array(np.asarray(self.head_offsets, dtype=np.int32)))


# 64-bit mix of the n-gram of order `n` ending at `pos`.
_MIX_SRC = """
    uint t = pos % (uint)T_LEN;                   // position inside its sequence
    ulong mixed = (ulong)(uint)ids[pos] * (((ulong)mult_hi[0] << 32) | (ulong)mult_lo[0]);
    bool alive = true;                            // no eos crossed yet
    for (uint j = 1u; j < n; ++j) {
        int tok = EOS;
        if (alive && t >= j SAME_SEQ) {
            tok = ids[pos - j];
            if (tok == EOS) alive = false;        // tokens before an eos are another document
        } else {
            alive = false;
        }
        mixed ^= (ulong)(uint)tok * (((ulong)mult_hi[j] << 32) | (ulong)mult_lo[j]);
    }
    uint mh = (uint)(mixed >> 32), ml = (uint)mixed;
"""

# `mixed mod p` for head `h`, result in `r`. A 64-bit `%` is slow on the
# GPU and was most of the kernel's time. For p <= 2^24 the remainder is
# folded with 32-bit operations only: the high word, then the low word
# one byte at a time ((r << 8) | byte stays below 2^32).
_MOD_SMALL = """
        uint p = (uint)head_sizes[h];
        uint r = mh % p;
        r = ((r << 8) | (ml >> 24)) % p;
        r = ((r << 8) | ((ml >> 16) & 255u)) % p;
        r = ((r << 8) | ((ml >> 8) & 255u)) % p;
        r = ((r << 8) | (ml & 255u)) % p;
"""
_MOD_WIDE = """
        uint r = (uint)(mixed % (ulong)(uint)head_sizes[h]);
"""

# One thread per (position, n-gram order): mix once, one modulus per head.
_IDS_SRC = """
    uint g = thread_position_in_grid.x;
    uint pos = thread_position_in_grid.y;
    if (g >= (uint)ORDERS || pos >= (uint)N_POS) return;
    uint n = g + 2u;
""" + _MIX_SRC + """
    for (uint k = 0u; k < (uint)HPN; ++k) {
        uint h = g * (uint)HPN + k;
        MODULO
        out[pos * (uint)HEADS + h] = (int)(r + (uint)head_offsets[h]);
    }
"""

# One thread per (position, head): mix, modulus, copy the row.
_LOOKUP_SRC = """
    uint h = thread_position_in_grid.x;
    uint pos = thread_position_in_grid.y;
    if (h >= (uint)HEADS || pos >= (uint)N_POS) return;
    uint n = h / (uint)HPN + 2u;
""" + _MIX_SRC + """
    {
        MODULO
        uint src = (r + (uint)head_offsets[h]) * (uint)DIM;
        uint dst = (pos * (uint)HEADS + h) * (uint)DIM;
        for (uint d = 0u; d < (uint)DIM; ++d) out[dst + d] = table[src + d];
    }
"""

_NAMES = ["ids", "mult_lo", "mult_hi", "head_sizes", "head_offsets"]
# packed rows: the token at pos-j is context only if no sequence starts in (pos-j, pos]
_SAME_SEQ = "&& seq[pos - j + 1u] == seq[pos - j]"
_kernels: dict = {}
_SMALL_P_MAX = 1 << 24


def _kernel(kind: str, small: bool, packed: bool = False):
    k = _kernels.get((kind, small, packed))
    if k is None:
        src = _LOOKUP_SRC if kind == "lookup" else _IDS_SRC
        src = src.replace("MODULO", _MOD_SMALL if small else _MOD_WIDE)
        k = mx.fast.metal_kernel(
            name=f"metalgrad_ngram_{kind}_{'p24' if small else 'p32'}{'_packed' if packed else ''}",
            input_names=_NAMES + (["seq"] if packed else []) + (["table"] if kind == "lookup" else []),
            output_names=["out"],
            source=src.replace("SAME_SEQ", _SAME_SEQ if packed else ""))
        _kernels[(kind, small, packed)] = k
    return k


def _template(spec: NGramHash, n_pos: int, t_len: int):
    return [("HEADS", spec.heads), ("HPN", spec.heads_per_ngram), ("N_POS", n_pos),
            ("T_LEN", t_len), ("EOS", spec.eos_token_id),
            ("ORDERS", spec.ngram_size - 1)]


def _small(spec: NGramHash) -> bool:
    return max(spec.head_sizes) <= _SMALL_P_MAX


def ngram_ids(input_ids: mx.array, spec: NGramHash,
              context: mx.array | None = None,
              seq_idx: mx.array | None = None) -> mx.array:
    """Table rows of every position and head: ``(B, T) -> (B, T, heads)`` int32.

    ``context`` (B, C) holds the tokens that came just before
    ``input_ids`` (C >= ngram_size - 1 gives the full history), for
    decoding in steps: the result is that of the whole sequence, for the
    last T positions. Without it the sequence starts at position 0.

    ``seq_idx`` (B, T) numbers the sequences packed into each row; where
    it changes, a new document starts and n-grams do not reach back
    across the change. The context belongs to the first sequence."""
    if context is not None:
        c = context.shape[1]
        full = mx.concatenate([context.astype(mx.int32), input_ids.astype(mx.int32)], axis=1)
        if seq_idx is not None:
            seq_idx = mx.concatenate([mx.repeat(seq_idx[:, :1], c, axis=1), seq_idx], axis=1)
        return ngram_ids(full, spec, seq_idx=seq_idx)[:, c:]
    b, t = input_ids.shape
    ids = input_ids.astype(mx.int32).reshape(-1)
    orders = spec.ngram_size - 1
    packed = seq_idx is not None
    if packed and tuple(seq_idx.shape) != (b, t):
        raise ValueError(f"seq_idx has shape {tuple(seq_idx.shape)}, input_ids {(b, t)}")
    extra = [seq_idx.astype(mx.int32).reshape(-1)] if packed else []
    (out,) = _kernel("ids", _small(spec), packed)(
        inputs=[ids, *spec._arrays(), *extra], template=_template(spec, b * t, t),
        grid=(orders, b * t, 1), threadgroup=(orders, 1, 1),
        output_shapes=[(b * t * spec.heads,)], output_dtypes=[mx.int32])
    return out.reshape(b, t, spec.heads)


def ngram_ids_numpy(input_ids, spec: NGramHash, seq_idx=None) -> np.ndarray:
    """The same hash in NumPy int64, written the way the reference does
    it (shifted copies of the sequence). Independent of the kernel; for tests."""
    ids = np.asarray(input_ids, dtype=np.int64)
    b, t = ids.shape
    pos = np.arange(t)
    eos_pos = np.where(ids == spec.eos_token_id, pos, -1)
    prev_incl = np.maximum.accumulate(eos_pos, axis=1)
    prev = np.concatenate([np.full((b, 1), -1), prev_incl[:, :-1]], axis=1)
    start = prev + 1
    if seq_idx is not None:
        seq = np.asarray(seq_idx)
        is_start = np.concatenate([np.zeros((b, 1), bool), seq[:, 1:] != seq[:, :-1]], axis=1)
        start = np.maximum(start, np.maximum.accumulate(np.where(is_start, pos, 0), axis=1))
    shifted = [ids]
    for s in range(1, spec.ngram_size):
        src = np.clip(pos - s, 0, None)
        valid = (pos[None, :] - start >= s) & (pos[None, :] - s >= 0)
        shifted.append(np.where(valid, ids[:, src], spec.eos_token_id))
    m = [np.int64(v) for v in spec.multipliers]
    blocks = []
    for n in range(2, spec.ngram_size + 1):
        mixed = shifted[0] * m[0]
        for j in range(1, n):
            mixed = mixed ^ (shifted[j] * m[j])
        lo = (n - 2) * spec.heads_per_ngram
        sizes = np.asarray(spec.head_sizes[lo:lo + spec.heads_per_ngram], dtype=np.int64)
        offs = np.asarray(spec.head_offsets[lo:lo + spec.heads_per_ngram], dtype=np.int64)
        blocks.append(np.remainder(mixed[..., None], sizes) + offs)
    return np.concatenate(blocks, axis=-1)


def _lookup_metal(input_ids: mx.array, table: mx.array, spec: NGramHash) -> mx.array:
    b, t = input_ids.shape
    dim = table.shape[1]
    ids = input_ids.astype(mx.int32).reshape(-1)
    (out,) = _kernel("lookup", _small(spec))(
        inputs=[ids, *spec._arrays(), table],
        template=_template(spec, b * t, t) + [("DIM", dim)],
        grid=(spec.heads, b * t, 1), threadgroup=(spec.heads, 1, 1),
        output_shapes=[(b * t * spec.heads * dim,)], output_dtypes=[table.dtype])
    return out.reshape(b, t, spec.heads * dim)


def ngram_embedding(input_ids: mx.array, table: mx.array, spec: NGramHash,
                    *, impl: str = "gather", context: mx.array | None = None,
                    seq_idx: mx.array | None = None) -> mx.array:
    """``(B, T)`` token ids -> ``(B, T, heads * dim)`` concatenated rows
    of ``table`` (``(rows, dim)``, ``rows >= spec.total_rows``).

    impl="gather" (default): `ngram_ids` kernel, then MLX indexing.
    impl="fused": hash and row copy in one kernel, no index tensor; its
        backward scatters the cotangent into the table.
    Both give the same values and the same gradient with respect to
    ``table``. ``context``, ``seq_idx``: see `ngram_ids` (always the gather path).
    """
    if table.shape[0] < spec.total_rows:
        raise ValueError(f"table has {table.shape[0]} rows, the hash needs {spec.total_rows}")
    if impl == "gather" or (impl == "fused" and (context is not None or seq_idx is not None)):
        idx = mx.stop_gradient(ngram_ids(input_ids, spec, context, seq_idx))
        b, t, h = idx.shape
        return table[idx].reshape(b, t, h * table.shape[1])
    if impl != "fused":
        raise ValueError(f"impl must be 'gather' or 'fused', got {impl!r}")

    @differentiable
    def op(table):
        return _lookup_metal(input_ids, table, spec)

    @op.vjp
    def _(primals, cotangent, output):
        # MLX hands a single-argument function its primal bare, not in a tuple
        single = not isinstance(primals, (list, tuple))
        tab = primals if single else primals[0]
        idx = ngram_ids(input_ids, spec).reshape(-1)
        cot = cotangent.reshape(-1, tab.shape[1]).astype(tab.dtype)
        grad = mx.zeros_like(tab).at[idx].add(cot)
        return grad if single else (grad,)

    return op(table)


# ── row-sparse training ──────────────────────────────────────────────────────
#
# `mx.grad` with respect to the table returns an array the size of the
# table: allocating and zero-filling it is the whole cost of the backward
# (8 ms for 3.2 M rows of 128 halves on an M3 Pro, against under 1 ms for
# the forward), and at Qwen4's 160 M rows it is 41 GB. A batch touches
# only `positions * heads` rows, so train those rows alone: keep the
# table frozen, give the rows the data touches a small trainable `delta`,
# and fold it back into the table once at the end.

def ngram_compact_rows(input_ids, spec: NGramHash) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the table that ``input_ids`` (any array-like ``(N, T)``,
    e.g. a whole dataset) touches: ``(rows, inverse)`` with ``rows`` the
    sorted unique row numbers and ``rows[inverse]`` the ``(N, T, heads)``
    ids. CPU / NumPy; run it once in data preparation."""
    ids = ngram_ids_numpy(np.asarray(input_ids), spec)
    rows, inverse = np.unique(ids, return_inverse=True)
    return rows, inverse.reshape(ids.shape).astype(np.int32)


def ngram_embedding_delta(input_ids: mx.array, table: mx.array, delta: mx.array,
                          inverse: mx.array, spec: NGramHash) -> mx.array:
    """`ngram_embedding` of a frozen ``table`` plus a trainable ``delta``
    over the touched rows only: ``table[ids] + delta[inverse]``, with
    ``inverse`` the batch's slice of `ngram_compact_rows`'s second result.
    No gradient reaches ``table``; the gradient on ``delta`` has the
    size of ``delta``."""
    idx = mx.stop_gradient(ngram_ids(input_ids, spec))
    b, t, h = idx.shape
    rows = mx.stop_gradient(table)[idx] + delta[inverse].astype(table.dtype)
    return rows.reshape(b, t, h * table.shape[1])


def ngram_merge_delta(table: mx.array, rows, delta: mx.array) -> mx.array:
    """The table with ``delta`` added to its ``rows`` (one copy of the table)."""
    return table.at[mx.array(np.asarray(rows))].add(delta.astype(table.dtype))


__all__ = [
    "NGramHash",
    "ngram_compact_rows",
    "ngram_embedding",
    "ngram_embedding_delta",
    "ngram_ids",
    "ngram_ids_numpy",
    "ngram_merge_delta",
]
