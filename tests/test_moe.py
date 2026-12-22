"""MoE dispatch (bucketed against the dense reference) and step-wise
n-gram hashing. The full block (router + dispatch + shared expert) was
also compared with `transformers` 5.28.0.dev0 `Qwen4MoeTextSparseMoeBlock`
on a 32-expert configuration: largest difference 7.6e-6 on a scale of 27."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from metalgrad.ops import (
    NGramHash,
    moe_dispatch,
    ngram_embedding,
    ngram_ids,
    topk_router,
)
from metalgrad.ops.moe import bucket_plan

R, H, I, E, K = 40, 16, 8, 12, 3


def _setup(seed=0, r=R):
    rng = np.random.default_rng(seed)
    f = lambda *s: mx.array(rng.standard_normal(s).astype(np.float32))
    x, gate_up, down = f(r, H), f(E, 2 * I, H) * 0.3, f(E, H, I) * 0.3
    w, idx = topk_router(f(r, E), K, norm=True)
    return x, idx, w, gate_up, down


def _close(a, b, tol=1e-5):
    a, b = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
    return np.abs(a - b).max() <= tol * (np.abs(b).max() + 1e-12)


def test_bucket_equals_dense():
    args = _setup()
    assert _close(moe_dispatch(*args), moe_dispatch(*args, impl="dense"))
    with pytest.raises(ValueError):
        moe_dispatch(*args, impl="loop")


def test_bucket_plan_gives_every_pair_its_own_slot_in_its_expert():
    _, idx, *_ = _setup()
    slot, cap = bucket_plan(idx, E)
    slot = np.array(slot)
    flat = np.array(idx).reshape(-1)
    assert len(np.unique(slot)) == len(slot)
    assert np.array_equal(slot // cap, flat)
    assert cap == np.bincount(flat, minlength=E).max()
    for e in range(E):                       # ranks 0..count-1, no holes
        ranks = np.sort(slot[flat == e] % cap)
        assert np.array_equal(ranks, np.arange(len(ranks)))


def test_skewed_routing_and_fixed_capacity():
    x, idx, w, gate_up, down = _setup()
    idx = mx.broadcast_to(mx.array([[0, 5, 11]]), (R, K))      # everyone picks the same three
    want = moe_dispatch(x, idx, w, gate_up, down, impl="dense")
    assert _close(moe_dispatch(x, idx, w, gate_up, down), want)
    assert bucket_plan(idx, E)[1] == R
    assert _close(moe_dispatch(x, idx, w, gate_up, down, capacity=R + 7), want)
    with pytest.raises(ValueError, match="capacity"):
        moe_dispatch(x, idx, w, gate_up, down, capacity=R - 1)


def test_gradients_equal_dense_for_every_input():
    x, idx, w, gate_up, down = _setup(1)
    coef = mx.array(np.random.default_rng(2).standard_normal((R, H)).astype(np.float32))

    def loss(impl):
        return lambda x, w, gu, dn: mx.sum(moe_dispatch(x, idx, w, gu, dn, impl=impl) * coef)

    got = mx.grad(loss("bucket"), argnums=(0, 1, 2, 3))(x, w, gate_up, down)
    want = mx.grad(loss("dense"), argnums=(0, 1, 2, 3))(x, w, gate_up, down)
    for name, a, b in zip(("x", "weights", "gate_up", "down"), got, want):
        assert _close(a, b, 1e-4), name
    # an expert nobody was routed to gets no gradient
    unused = np.setdiff1d(np.arange(E), np.unique(np.array(idx)))
    if len(unused):
        assert not np.array(got[2])[unused].any()


def test_half_precision_keeps_dtype():
    x, idx, w, gate_up, down = _setup()
    h = lambda a: a.astype(mx.float16)
    out = moe_dispatch(h(x), idx, h(w), h(gate_up), h(down))
    assert out.dtype == mx.float16
    assert _close(out.astype(mx.float32), moe_dispatch(x, idx, w, gate_up, down), 2e-2)


# ── n-gram hashing in steps ──────────────────────────────────────────────────

def test_context_reproduces_the_whole_sequence():
    spec = NGramHash.build(vocab_size=500, ngram_size=3, heads_per_ngram=4,
                           vocab_size_base=97, eos_token_id=7)
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 500, (3, 30)); ids[0, 12] = 7; ids[1, 19:21] = 7
    full = np.array(ngram_ids(mx.array(ids), spec))
    for cut in (1, 2, 13, 20, 21, 29):       # including cuts right after an eos
        for ctx in (2, 5):
            lo = max(cut - ctx, 0)
            step = ngram_ids(mx.array(ids[:, cut:]), spec, context=mx.array(ids[:, lo:cut]))
            assert np.array_equal(np.array(step), full[:, cut:]), (cut, ctx)
    # token by token, as in generation
    for t in range(2, 30):
        one = ngram_ids(mx.array(ids[:, t:t + 1]), spec, context=mx.array(ids[:, t - 2:t]))
        assert np.array_equal(np.array(one)[:, 0], full[:, t])
    # an all-eos context is the start of a sequence
    eos = mx.full((3, 2), 7)
    assert np.array_equal(np.array(ngram_ids(mx.array(ids), spec, context=eos)), full)

    table = mx.array(rng.standard_normal((spec.table_rows(), 4)).astype(np.float32))
    whole = np.array(ngram_embedding(mx.array(ids), table, spec))
    for impl in ("gather", "fused"):
        part = ngram_embedding(mx.array(ids[:, 10:]), table, spec, impl=impl,
                               context=mx.array(ids[:, 8:10]))
        assert np.array_equal(np.array(part), whole[:, 10:])
