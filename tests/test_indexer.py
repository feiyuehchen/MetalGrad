"""Sparse-attention indexer: grouping and selection against a
position-by-position Python reference, plus the small-k top-k kernel
and packed sequences in the n-gram hash.

Everything here was also compared with `transformers` 5.28.0.dev0
(`prepare_compression_groups`, `select_compression_indices`,
`build_selection_mask`, `create_compression_mask`, the
`Qwen4MoeTextQSAIndexer` module with random weights, and
`Qwen4MoeTextNGramEmbedding` with `seq_idx`): identical groups, tails,
indices and masks on padded, packed and two-step inputs."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from metalgrad.ops import NGramHash, ngram_embedding, ngram_ids, topk, topk_router
from metalgrad.ops.indexer import (
    compression_counts,
    compression_groups,
    indexer_mask,
    indexer_scores,
    indexer_select,
    packed_compression_counts,
    select_compression_indices,
    selection_mask,
)
from metalgrad.ops.ngram_embedding import ngram_ids_numpy

G = 4


def _rng(seed=0):
    return np.random.default_rng(seed)


def _reference_selection(scores, valid, budget, g, include_tail=True):
    """One query at a time: rank the complete groups, expand, add the tail."""
    b, s, _ = scores.shape
    width = budget + (g - 1 if include_tail else 0)
    out = np.full((b, s, width), -1, dtype=np.int64)
    for i in range(b):
        where = np.flatnonzero(valid[i])                 # rank -> position
        for t in range(s):
            if not valid[i, t]:
                continue
            seen = int(valid[i, :t + 1].sum())
            complete = seen // g
            order = sorted(range(complete), key=lambda c: -scores[i, t, c])[:budget // g]
            ranks = [c * g + o for c in order for o in range(g)]
            out[i, t, :len(ranks)] = where[ranks]
            if include_tail:
                rest = list(range(complete * g, seen))
                out[i, t, budget:budget + len(rest)] = where[rest]
    return out


def _by_position(sel, budget):
    """The budget part with its valid entries sorted; padding stays behind."""
    head = np.where(sel[..., :budget] < 0, np.iinfo(np.int32).max, sel[..., :budget])
    head = np.sort(head, axis=-1)
    head = np.where(head == np.iinfo(np.int32).max, -1, head)
    return np.concatenate([head, sel[..., budget:]], axis=-1)


# ── counts ───────────────────────────────────────────────────────────────────

def test_counts():
    m = mx.array([[0, 0, 1, 1, 1], [1, 1, 1, 0, 1]])
    assert np.array(compression_counts(m)).tolist() == [[0, 0, 0, 1, 2, 3], [0, 1, 2, 3, 3, 4]]
    assert np.array(compression_counts(batch=2, length=3)).tolist() == [[0, 1, 2, 3]] * 2
    # five tokens in sequences of 3 and 2, groups of 4 (the reference's example)
    assert np.array(packed_compression_counts([0, 3, 5], 4)).tolist() == [-4, -3, -2, -1, 0, 1, 2, 3, 5, 6]
    with pytest.raises(ValueError):
        compression_counts()
    with pytest.raises(ValueError):
        packed_compression_counts([0, 3, 3], 4)


# ── grouping ─────────────────────────────────────────────────────────────────

def test_groups_skip_padding_and_keep_the_tail():
    x = _rng().standard_normal((2, 11, 3)).astype(np.float32)
    valid = np.ones((2, 11), dtype=np.int32)
    valid[0, :2] = 0
    valid[1, 5] = 0
    groups, tail = compression_groups(mx.array(x), compression_counts(mx.array(valid)), G)
    groups, tail = np.array(groups), np.array(tail)
    assert groups.shape == (2, 3, G, 3) and tail.shape == (2, G, 3)
    for i in range(2):
        toks = x[i][valid[i] == 1]
        want = np.zeros((4 * G, 3), dtype=np.float32)
        want[:len(toks)] = toks
        assert np.array_equal(groups[i].reshape(-1, 3), want[:3 * G])
        n_full = len(toks) // G
        assert np.array_equal(tail[i], want[n_full * G:(n_full + 1) * G])


@pytest.mark.parametrize("cut", [1, 4, 6, 9, 13])
def test_groups_in_two_steps_equal_one_pass(cut):
    x = _rng(1).standard_normal((2, 14, 3)).astype(np.float32)
    valid = np.ones((2, 14), dtype=np.int32)
    valid[0, :3] = 0
    counts = compression_counts(mx.array(valid))
    whole, whole_tail = compression_groups(mx.array(x), counts, G)
    first, tail = compression_groups(mx.array(x[:, :cut]), counts[:, :cut + 1], G)
    second, tail2 = compression_groups(mx.array(x[:, cut:]), counts, G, tail=tail)
    assert np.array_equal(np.array(tail2), np.array(whole_tail))
    whole, first, second = np.array(whole), np.array(first), np.array(second)
    for i in range(2):
        done = int(valid[i, :cut].sum()) // G            # groups finished in step one
        total = int(valid[i].sum()) // G
        assert np.array_equal(first[i, :done], whole[i, :done])
        assert np.array_equal(second[i, :total - done], whole[i, done:total])


def test_groups_are_differentiable():
    x = _rng(2).standard_normal((2, 10, 3)).astype(np.float32)
    valid = np.ones((2, 10), dtype=np.int32)
    valid[1, :3] = 0
    counts = compression_counts(mx.array(valid))
    w = mx.array(_rng(3).standard_normal((3, G, 3)).astype(np.float32))

    def loss(s):
        groups, tail = compression_groups(s, counts, G)
        return (groups * w).sum() + 2.0 * tail.sum()

    got = np.array(mx.grad(loss)(mx.array(x)))
    want = np.zeros_like(x)
    wn = np.array(w).reshape(-1, 3)
    for i in range(2):
        pos = np.flatnonzero(valid[i])
        n_full = len(pos) // G
        for r, p in enumerate(pos):
            want[i, p] = wn[r] + (2.0 if r >= n_full * G else 0.0)
    assert np.allclose(got, want, atol=1e-6)


# ── selection ────────────────────────────────────────────────────────────────

def test_selection_example_from_the_reference():
    # tokens [PAD, A, B, PAD, C, D, E], groups of 2, budget 2: the last
    # query sees groups AB and CD, keeps CD (higher score) and its own tail E
    valid = mx.array([[0, 1, 1, 0, 1, 1, 1]])
    scores = np.zeros((1, 7, 4), dtype=np.float32)
    scores[0, :, 1] = 1.0
    sel = select_compression_indices(mx.array(scores), compression_counts(valid), 2, 2)
    sel = np.array(sel)
    assert sel[0, 6].tolist() == [4, 5, 6]
    assert sel[0, 5].tolist() == [4, 5, -1]              # D completes CD, no tail
    assert sel[0, 4].tolist() == [1, 2, 4]               # C: only AB is complete
    assert sel[0, 3].tolist() == [-1, -1, -1]            # padding selects nothing
    assert sel[0, 1].tolist() == [-1, -1, 1]             # A: nothing complete, itself as tail


@pytest.mark.parametrize("impl", ["metal", "mx"])
@pytest.mark.parametrize("budget,include_tail", [(8, True), (8, False), (64, True), (4, True)])
def test_selection_matches_reference(impl, budget, include_tail):
    b, s = 3, 37
    n_groups = (s + G - 1) // G
    scores = _rng(4).standard_normal((b, s, n_groups)).astype(np.float32)
    valid = np.ones((b, s), dtype=np.int32)
    valid[0, :5] = 0
    valid[1, 17:20] = 0
    got = np.array(select_compression_indices(
        mx.array(scores), compression_counts(mx.array(valid)), budget, G,
        include_tail=include_tail, impl=impl))
    want = _reference_selection(scores, valid, budget, G, include_tail)
    assert got.shape == want.shape and got.dtype == np.int32
    if impl == "metal":                                   # same set, another order; -1 last
        got, want = _by_position(got, budget), _by_position(want, budget)
    assert np.array_equal(got, want)


def test_selection_is_causal():
    """No query selects a position after its own."""
    b, s = 2, 30
    scores = _rng(5).standard_normal((b, s, 8)).astype(np.float32)
    counts = compression_counts(batch=b, length=s)
    sel = np.array(select_compression_indices(mx.array(scores), counts, 8, G))
    t = np.arange(s)[None, :, None]
    assert (sel <= t).all()
    # the token that completes a group may select that group, itself included
    assert sel[0, 3, :4].tolist() == [0, 1, 2, 3] and (sel[0, 2, :8] == -1).all()


def test_selection_keeps_packed_sequences_apart():
    lens = [7, 12, 11]
    cu = np.concatenate([[0], np.cumsum(lens)])
    s = int(cu[-1])
    counts = packed_compression_counts(cu, G)
    n_groups = (counts.shape[0] - 1 + G - 1) // G
    scores = _rng(6).standard_normal((1, s, n_groups)).astype(np.float32)
    sel = np.array(select_compression_indices(mx.array(scores), counts, 8, G))[0]
    first_group = 0
    for a, b_ in zip(cu[:-1], cu[1:]):
        for t in range(a, b_):
            local = t - a + 1                             # tokens of this sequence so far
            row = sel[t]
            got = row[row >= 0]
            assert ((got >= a) & (got <= t)).all()        # own sequence, no future
            complete = local // G
            order = sorted(range(complete), key=lambda c: -scores[0, t, first_group + c])[:2]
            want = sorted(a + c * G + o for c in order for o in range(G))
            assert sorted(row[:len(want)].tolist()) == want and (row[len(want):8] == -1).all()
            rest = list(range(a + complete * G, t + 1))
            assert row[8:8 + len(rest)].tolist() == rest and (row[8 + len(rest):] == -1).all()
        first_group += (b_ - a) // G + 1


def test_packed_groups_start_at_a_group_boundary():
    x = _rng(7).standard_normal((1, 9, 2)).astype(np.float32)
    counts = packed_compression_counts([0, 3, 9], G)
    groups, _ = compression_groups(mx.array(x), counts, G)
    groups = np.array(groups)[0]
    assert np.array_equal(groups[0, :3], x[0, :3]) and not groups[0, 3].any()
    assert np.array_equal(groups[1], x[0, 3:7])
    assert np.array_equal(groups[2, :2], x[0, 7:9]) and not groups[2, 2:].any()


def test_scores_and_select():
    q = _rng(8).standard_normal((2, 9, 3, 5)).astype(np.float32)
    k = _rng(9).standard_normal((2, 3, 5)).astype(np.float32)
    want = np.maximum(np.einsum("bqhd,bkd->bqhk", q, k), 0).sum(-2) / np.sqrt(5)
    got = indexer_scores(mx.array(q).astype(mx.float16), mx.array(k).astype(mx.float16))
    assert got.dtype == mx.float32 and np.allclose(np.array(got), want, atol=2e-2)
    counts = compression_counts(batch=2, length=9)
    a = indexer_select(mx.array(q), mx.array(k), counts, 4, G)
    b = select_compression_indices(indexer_scores(mx.array(q), mx.array(k)), counts, 4, G)
    assert np.array_equal(np.array(a), np.array(b))


def _cases():
    pad = np.ones((3, 41), dtype=np.int32)
    pad[0, :6] = 0
    pad[1, 13:15] = 0
    pad[2, 40] = 0
    yield "plain", compression_counts(batch=2, length=41), 2, 41, 11
    yield "padded", compression_counts(mx.array(pad)), 3, 41, 11
    packed = packed_compression_counts([0, 9, 10, 26, 41], G)
    yield "packed", packed, 1, 41, (packed.shape[0] - 1 + G - 1) // G
    yield "wide", compression_counts(batch=1, length=700), 1, 700, 175


@pytest.mark.parametrize("budget,include_tail", [(8, True), (20, False), (400, True)])
def test_mask_kernel_equals_indices_then_scatter(budget, include_tail):
    for name, counts, b, s, n_groups in _cases():
        scores = _rng(21).standard_normal((b, s, n_groups)).astype(np.float32)
        scores = mx.array(np.round(scores * 2) / 2)       # equal scores: the tie rule matters
        idx = select_compression_indices(scores, counts, budget, G, include_tail=include_tail)
        want = np.array(selection_mask(idx, s))
        got = indexer_mask(scores, counts, budget, G, include_tail=include_tail)
        assert got.dtype == mx.bool_ and np.array_equal(np.array(got), want), name
        # the MLX path selects the same number of tokens (ties may fall differently)
        ref = select_compression_indices(scores, counts, budget, G,
                                         include_tail=include_tail, impl="mx")
        assert (np.array(ref) >= 0).sum() == want.sum(), name


def test_mask_kernel_with_a_longer_or_shorter_key_value_axis():
    scores = mx.array(_rng(22).standard_normal((2, 30, 8)).astype(np.float32))
    counts = compression_counts(batch=2, length=30)
    full = np.array(indexer_mask(scores, counts, 8, G))
    longer = np.array(indexer_mask(scores, counts, 8, G, kv_length=37))
    assert np.array_equal(longer[..., :30], full) and not longer[..., 30:].any()
    assert np.array_equal(np.array(indexer_mask(scores, counts, 8, G, kv_length=12)), full[..., :12])


def test_decode_step_selects_from_the_whole_history():
    """One new query against 29 cached tokens: counts cover the history,
    scores have one row."""
    scores = _rng(23).standard_normal((1, 30, 8)).astype(np.float32)
    counts = compression_counts(batch=1, length=30)
    whole = np.array(select_compression_indices(mx.array(scores), counts, 8, G))
    step = np.array(select_compression_indices(mx.array(scores[:, -1:]), counts, 8, G))
    assert np.array_equal(step[0, 0], whole[0, -1])
    mask = np.array(indexer_mask(mx.array(scores[:, -1:]), counts, 8, G, kv_length=30))
    assert np.array_equal(mask[0, 0], np.array(indexer_mask(mx.array(scores), counts, 8, G))[0, -1])


def test_minus_infinity_scores_and_bad_arguments():
    scores = np.zeros((1, 12, 3), dtype=np.float32)
    scores[0, :, 0] = -np.inf
    counts = compression_counts(batch=1, length=12)
    sel = np.array(select_compression_indices(mx.array(scores), counts, 8, G))
    assert sel[0, 11].tolist() == [4, 5, 6, 7, 8, 9, 10, 11, -1, -1, -1]
    assert sel[0, 7].tolist() == [4, 5, 6, 7, -1, -1, -1, -1, -1, -1, -1]
    with pytest.raises(ValueError):
        select_compression_indices(mx.array(scores), counts, 2, G)
    with pytest.raises(ValueError):
        select_compression_indices(mx.array(scores), counts, 8, G, impl="cpu")


def test_selection_mask():
    idx = mx.array([[[0, 3, -1], [2, 2, 9]], [[-1, -1, -1], [4, 0, 1]]])
    m = np.array(selection_mask(idx, 5))
    assert m.dtype == np.bool_ and m.shape == (2, 2, 5)
    assert m.astype(int).tolist() == [[[1, 0, 0, 1, 0], [0, 0, 1, 0, 0]],
                                      [[0, 0, 0, 0, 0], [1, 1, 0, 0, 1]]]


def test_attention_over_the_selection_equals_attention_over_gathered_tokens():
    b, s, d = 1, 21, 8
    rng = _rng(10)
    q, k, v = (mx.array(rng.standard_normal((b, 1, s, d)).astype(np.float32)) for _ in range(3))
    scores = mx.array(rng.standard_normal((b, s, 6)).astype(np.float32))
    sel = select_compression_indices(scores, compression_counts(batch=b, length=s), 8, G)
    out = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=d ** -0.5, mask=selection_mask(sel, s)[:, None])
    sel_n, out_n = np.array(sel)[0], np.array(out)[0, 0]
    qn, kn, vn = (np.array(a)[0, 0] for a in (q, k, v))
    for t in range(s):
        keep = sel_n[t][sel_n[t] >= 0]
        logits = kn[keep] @ qn[t] * d ** -0.5
        p = np.exp(logits - logits.max())
        assert np.allclose(out_n[t], (p / p.sum()) @ vn[keep], atol=1e-5)


# ── small-k top-k kernel ─────────────────────────────────────────────────────

@pytest.mark.parametrize("shape,k", [((5, 256), 8), ((7, 64), 4), ((3, 1024), 8), ((9, 5), 5),
                                     ((4, 33), 1), ((2, 3, 100), 7), ((6, 8), 8)])
def test_small_k_kernel_is_sorted_and_stable(shape, k):
    x = _rng(11).standard_normal(shape).astype(np.float32)
    x = np.round(x * 4) / 4                               # plenty of equal values
    v, i = topk(mx.array(x), k, impl="metal")
    want = np.argsort(-x, axis=-1, kind="stable")[..., :k]
    assert np.array_equal(np.array(i), want)
    assert np.array_equal(np.array(v), np.take_along_axis(x, want, -1))


def test_small_k_kernel_handles_infinities_and_halves():
    x = np.full((2, 40), -np.inf, dtype=np.float32)
    x[0, [3, 30]] = [2.0, np.inf]
    x[1, 5] = -1e30
    _, i = topk(mx.array(x), 4, mask_neg_inf=True, impl="metal")
    assert np.array(i).tolist() == [[30, 3, -1, -1], [5, -1, -1, -1]]
    _, raw = topk(mx.array(x), 4, impl="metal")
    assert np.array(raw).tolist() == [[30, 3, 0, 1], [5, 0, 1, 2]]
    h = _rng(12).standard_normal((4, 256)).astype(np.float16)
    _, ih = topk(mx.array(h), 8, impl="metal")
    assert np.array_equal(np.array(ih), np.argsort(-h, axis=-1, kind="stable")[:, :8])


@pytest.mark.parametrize("norm", [False, True])
def test_router_on_the_small_k_kernel(norm):
    logits = _rng(13).standard_normal((50, 256)).astype(np.float32) * 3
    w, idx = topk_router(mx.array(logits), 8, norm=norm)
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    want_idx = np.argsort(-logits, axis=-1, kind="stable")[:, :8]
    want = np.take_along_axis(p, want_idx, -1)
    if norm:
        want = want / want.sum(-1, keepdims=True)
    assert np.array_equal(np.array(idx), want_idx)
    assert np.allclose(np.array(w), want, atol=1e-6)

    def loss(z):
        ww, _ = topk_router(z, 8, norm=norm)
        return (ww * mx.arange(1, 9)).sum()

    def dense(z):
        pr = mx.softmax(z, axis=-1)
        sel = mx.take_along_axis(pr, mx.array(want_idx), axis=-1)
        if norm:
            sel = sel / sel.sum(axis=-1, keepdims=True)
        return (sel * mx.arange(1, 9)).sum()

    z = mx.array(logits)
    assert np.allclose(np.array(mx.grad(loss)(z)), np.array(mx.grad(dense)(z)), atol=1e-6)


# ── packed sequences in the n-gram hash ──────────────────────────────────────

def _spec():
    return NGramHash.build(vocab_size=500, ngram_size=4, heads_per_ngram=3,
                           vocab_size_base=1000, eos_token_id=7)


def test_packed_ngrams_equal_separate_sequences():
    spec = _spec()
    rng = _rng(14)
    parts = [rng.integers(8, 500, n) for n in (5, 1, 9, 2)]
    parts[2][4] = spec.eos_token_id                       # an eos inside a sequence
    row = np.concatenate(parts)[None, :]
    seq = np.concatenate([np.full(len(p), 10 + j) for j, p in enumerate(parts)])[None, :]
    got = np.array(ngram_ids(mx.array(row), spec, seq_idx=mx.array(seq)))[0]
    want = np.concatenate([np.array(ngram_ids(mx.array(p[None, :]), spec))[0] for p in parts])
    assert np.array_equal(got, want)
    assert np.array_equal(got, ngram_ids_numpy(row, spec, seq)[0])
    assert not np.array_equal(got, np.array(ngram_ids(mx.array(row), spec))[0])


def test_packed_ngrams_with_context_and_embedding():
    spec = _spec()
    rng = _rng(15)
    row = rng.integers(8, 500, (2, 12))
    seq = np.zeros((2, 12), dtype=np.int64)
    seq[0, 7:] = 1
    seq[1, 1:] = 1
    whole = np.array(ngram_ids(mx.array(row), spec, seq_idx=mx.array(seq)))
    for cut in (1, 3, 7, 8):
        tail = np.array(ngram_ids(mx.array(row[:, cut:]), spec, context=mx.array(row[:, :cut]),
                                  seq_idx=mx.array(seq[:, cut:])))
        # the context counts as part of the first sequence of the new tokens,
        # so only cuts that do not split a sequence from its own id agree
        same = [i for i in range(2) if (seq[i, :cut] == seq[i, cut]).all()]
        assert np.array_equal(tail[same], whole[same, cut:])
    table = mx.array(rng.standard_normal((spec.total_rows, 4)).astype(np.float32))
    for impl in ("gather", "fused"):
        e = ngram_embedding(mx.array(row), table, spec, impl=impl, seq_idx=mx.array(seq))
        assert np.array_equal(np.array(e), np.array(table)[whole].reshape(2, 12, -1))
    with pytest.raises(ValueError):
        ngram_ids(mx.array(row), spec, seq_idx=mx.array(seq[:, :5]))


@pytest.mark.parametrize("shape", [(2, 37, 3, 20, 11), (1, 1, 4, 16, 70), (1, 48, 1, 8, 32)])
def test_scoring_kernel_equals_the_matmul(shape):
    b, nq, h, d, g = shape
    q = mx.array(_rng(30).standard_normal((b, nq, h, d)).astype(np.float32))
    k = mx.array(_rng(31).standard_normal((b, g, d)).astype(np.float32))
    a, ref = np.array(indexer_scores(q, k)), np.array(indexer_scores(q, k, impl="mx"))
    assert a.shape == (b, nq, g) and np.allclose(a, ref, atol=1e-5)
    with pytest.raises(ValueError):
        indexer_scores(q, k, impl="cpu")


def test_static_counts_with_a_negative_prefix():
    """Counts for a preallocated cache: a negative run in front of a 2-D
    mask. Same choices as without it, positions in the longer cache."""
    valid = np.ones((2, 30), dtype=np.int32)
    valid[0, :5] = 0
    plain = compression_counts(mx.array(valid))
    static = mx.concatenate([mx.broadcast_to(mx.arange(-12, 0), (2, 12)), plain], axis=1)
    x = mx.array(_rng(32).standard_normal((2, 30, 3)).astype(np.float32))
    for a, b in zip(compression_groups(x, plain, G), compression_groups(x, static, G)):
        assert np.array_equal(np.array(a), np.array(b))
    scores = mx.array(_rng(33).standard_normal((2, 30, 8)).astype(np.float32))
    for impl in ("metal", "mx"):
        assert np.array_equal(np.array(select_compression_indices(scores, plain, 8, G, impl=impl)),
                              np.array(select_compression_indices(scores, static, 8, G, impl=impl)))
    mask = np.array(indexer_mask(scores, static, 8, G, kv_length=42))
    assert np.array_equal(mask[..., :30], np.array(indexer_mask(scores, plain, 8, G)))
    assert not mask[..., 30:].any()
