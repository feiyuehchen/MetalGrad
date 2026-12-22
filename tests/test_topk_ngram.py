"""Top-k and hashed n-gram embedding: both implementations against
NumPy, gradients against MLX indexing. The n-gram constants and ids
were also compared with `transformers` 5.28.0.dev0
(`Qwen4MoeTextNGramEmbedding`, real Qwen4-35B-A3B config): identical
ids on 4 x 300 tokens; the values pinned below come from that run."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from metalgrad.ops import NGramHash, ngram_embedding, ngram_ids, topk, topk_router
from metalgrad.ops.ngram_embedding import (
    ngram_compact_rows,
    ngram_embedding_delta,
    ngram_ids_numpy,
    ngram_merge_delta,
)

IMPLS = ["metal", "mx"]


def _x(shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


# ── top-k ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("shape,k", [((6, 256), 8), ((2, 5, 300), 64), ((3, 17), 17), ((4, 9), 1)])
def test_topk_matches_numpy(impl, shape, k):
    x = _x(shape)
    v, i = topk(mx.array(x), k, impl=impl)
    want = np.sort(x, axis=-1)[..., ::-1][..., :k]
    assert v.shape == (*shape[:-1], k) and i.dtype == mx.int32
    assert np.array_equal(np.array(v), want)
    assert np.array_equal(np.take_along_axis(x, np.array(i), -1), want)
    vu, iu = topk(mx.array(x), k, sorted=False, impl=impl)
    assert np.array_equal(np.sort(np.array(vu), -1)[..., ::-1], want)


@pytest.mark.parametrize("impl", IMPLS)
def test_topk_clamps_k_and_handles_extremes(impl):
    x = np.array([[0.0, -0.0, 3.5, -1e30, 1e30, -np.inf, 2.0, np.inf]], dtype=np.float32)
    v, i = topk(mx.array(x), 99, impl=impl)
    assert v.shape == (1, 8)
    assert np.array_equal(np.array(v)[0, :4], np.array([np.inf, 1e30, 3.5, 2.0], dtype=np.float32))
    assert np.array(v)[0, -1] == -np.inf and np.array(i)[0, -1] == 5
    with pytest.raises(ValueError):
        topk(mx.array(x), 0, impl=impl)
    with pytest.raises(ValueError):
        topk(mx.array(x), 2, impl="cuda")


def test_metal_topk_keeps_the_lowest_index_among_ties():
    x = np.zeros((3, 40), dtype=np.float32)
    x[:, [7, 21]] = 1.0                       # two clear winners, 38 tied at zero
    _, i = topk(mx.array(x), 6, sorted=False, impl="metal")
    assert np.array(i).tolist() == [[7, 21, 0, 1, 2, 3]] * 3


@pytest.mark.parametrize("impl", IMPLS)
def test_topk_masks_minus_infinity(impl):
    x = _x((4, 30))
    x[:, 5:] = -np.inf                        # 5 live candidates, budget 12
    v, i = topk(mx.array(x), 12, mask_neg_inf=True, impl=impl)
    i = np.array(i)
    assert (np.sort(i[:, :5], -1) == np.arange(5)).all()
    assert (i[:, 5:] == -1).all() and np.isinf(np.array(v)[:, 5:]).all()


@pytest.mark.parametrize("impl", IMPLS)
def test_topk_gradient_goes_to_the_selected_entries(impl):
    x = mx.array(_x((5, 40)))
    w = mx.array(_x((5, 6), 1))
    g = mx.grad(lambda x: mx.sum(topk(x, 6, impl=impl)[0] * w))(x)
    order = np.argsort(-np.array(x), axis=-1)[:, :6]
    want = np.zeros((5, 40), dtype=np.float32)
    np.put_along_axis(want, order, np.array(w), axis=-1)
    assert np.allclose(np.array(g), want)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("norm", [False, True])
def test_router_matches_softmax_then_topk(impl, norm):
    logits = _x((7, 3, 256)) * 2
    w, i = topk_router(mx.array(logits), 8, norm=norm, impl=impl)
    p = np.exp(logits - logits.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    order = np.argsort(-p, axis=-1)[..., :8]
    want = np.take_along_axis(p, order, -1)
    if norm:
        want = want / want.sum(-1, keepdims=True)
        assert np.allclose(np.array(w).sum(-1), 1.0, atol=1e-5)
    assert np.array_equal(np.array(i), order)
    assert np.allclose(np.array(w), want, atol=1e-6)
    half, _ = topk_router(mx.array(logits).astype(mx.float16), 8, norm=norm, impl=impl)
    assert half.dtype == mx.float16


def test_router_gradient_matches_dense_reference():
    logits = mx.array(_x((6, 32)))
    coef = mx.array(_x((6, 4), 2))

    def ref(z):
        p = mx.softmax(z, axis=-1)
        idx = mx.stop_gradient(mx.argsort(-p, axis=-1)[:, :4])
        w = mx.take_along_axis(p, idx, axis=-1)
        return mx.sum(w / mx.sum(w, axis=-1, keepdims=True) * coef)

    for impl in IMPLS:
        g = mx.grad(lambda z: mx.sum(topk_router(z, 4, norm=True, impl=impl)[0] * coef))(logits)
        assert np.allclose(np.array(g), np.array(mx.grad(ref)(logits)), atol=1e-6)


# ── n-gram embedding ─────────────────────────────────────────────────────────

QWEN4 = dict(vocab_size=248320, ngram_size=3, heads_per_ngram=8,
             vocab_size_base=10_000_000, eos_token_id=248044, seed=1234)


def _small(**kw):
    base = dict(vocab_size=500, ngram_size=3, heads_per_ngram=4, vocab_size_base=97,
                eos_token_id=7)
    base.update(kw)
    return NGramHash.build(**base)


def test_constants_are_those_of_qwen4_35b():
    spec = NGramHash.build(**QWEN4)
    assert spec.multipliers == (23703573157769, 20109073645365, 8052911324071)
    assert spec.heads == 16
    assert spec.head_sizes[:3] == (10000019, 10000079, 10000103)
    assert spec.head_offsets[1] == 10000019
    assert spec.table_rows(512) == 160003584          # the checkpoint's table length
    assert all(m % 2 == 1 and m * 248320 < 2 ** 63 for m in spec.multipliers)


@pytest.mark.parametrize("kw", [QWEN4, dict(vocab_size=500, ngram_size=4, heads_per_ngram=3,
                                           vocab_size_base=97, eos_token_id=7),
                                dict(vocab_size=60000, ngram_size=2, heads_per_ngram=5,
                                     vocab_size_base=1000, eos_token_id=0, layer_index=3),
                                # head sizes above 2^24: the 64-bit modulus path
                                dict(vocab_size=1000, ngram_size=3, heads_per_ngram=2,
                                     vocab_size_base=40_000_000, eos_token_id=1)])
def test_ids_match_numpy_including_eos_boundaries(kw):
    spec = NGramHash.build(**kw)
    rng = np.random.default_rng(0)
    eos = spec.eos_token_id
    ids = rng.integers(0, kw["vocab_size"], (5, 64))
    ids[0, 10] = eos; ids[1, :3] = eos; ids[2, 62:] = eos; ids[3, 20:23] = eos
    ids[4] = eos
    got = np.array(ngram_ids(mx.array(ids), spec))
    want = ngram_ids_numpy(ids, spec)
    assert got.shape == (5, 64, spec.heads) and np.array_equal(got, want)
    lo = np.asarray(spec.head_offsets); hi = lo + np.asarray(spec.head_sizes)
    assert (got >= lo).all() and (got < hi).all()      # every head stays in its own slice


def test_ngrams_do_not_cross_eos_or_the_sequence_start():
    spec = _small()
    eos = spec.eos_token_id
    a = np.array([[11, 12, 13, eos, 21, 22, 23]])
    b = np.array([[31, 32, 33, eos, 21, 22, 23]])      # a different first document
    ia, ib = (np.array(ngram_ids(mx.array(x), spec)) for x in (a, b))
    assert np.array_equal(ia[0, 4:], ib[0, 4:])
    assert not np.array_equal(ia[0, 1], ib[0, 1])
    # the first token after eos sees the same context as a sequence start
    start = np.array(ngram_ids(mx.array([[21, 22, 23]]), spec))
    assert np.array_equal(ia[0, 4:], start[0])
    # and position t depends on tokens t-2..t only
    c = a.copy(); c[0, 0] = 99
    ic = np.array(ngram_ids(mx.array(c), spec))
    assert np.array_equal(ia[0, 3:], ic[0, 3:]) and not np.array_equal(ia[0, 2], ic[0, 2])


@pytest.mark.parametrize("impl", ["gather", "fused"])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
def test_embedding_values(impl, dtype):
    spec = _small()
    rng = np.random.default_rng(1)
    ids = rng.integers(0, 500, (3, 20)); ids[1, 5] = spec.eos_token_id
    table = mx.array(rng.standard_normal((spec.table_rows(64), 6)).astype(np.float32)).astype(dtype)
    out = ngram_embedding(mx.array(ids), table, spec, impl=impl)
    assert out.shape == (3, 20, spec.heads * 6) and out.dtype == dtype
    want = np.array(table.astype(mx.float32))[ngram_ids_numpy(ids, spec)].reshape(3, 20, -1)
    assert np.array_equal(np.array(out.astype(mx.float32)), want)


@pytest.mark.parametrize("impl", ["gather", "fused"])
def test_embedding_gradient_is_a_scatter_add(impl):
    spec = _small(vocab_size_base=11)                  # tiny table: rows are hit many times
    rng = np.random.default_rng(2)
    ids = rng.integers(0, 500, (4, 30))
    table = mx.array(rng.standard_normal((spec.table_rows(), 5)).astype(np.float32))
    cot = rng.standard_normal((4, 30, spec.heads * 5)).astype(np.float32)
    g = mx.grad(lambda t: mx.sum(ngram_embedding(mx.array(ids), t, spec, impl=impl)
                                 * mx.array(cot)))(table)
    want = np.zeros(table.shape, dtype=np.float64)
    np.add.at(want, ngram_ids_numpy(ids, spec).reshape(-1), cot.reshape(-1, 5))
    assert np.abs(want).max() > 1 and np.allclose(np.array(g), want, atol=1e-4)


def test_fused_lookup_on_the_wide_modulus_path():
    spec = NGramHash.build(vocab_size=1000, ngram_size=2, heads_per_ngram=1,
                           vocab_size_base=17_000_000, eos_token_id=1)
    assert max(spec.head_sizes) > 2 ** 24
    ids = np.random.default_rng(3).integers(0, 1000, (2, 16))
    # the row number in two float32-exact columns (float32 is exact only to 2^24)
    r = mx.arange(spec.total_rows, dtype=mx.int32)
    table = mx.stack([r >> 12, r & 4095], axis=1).astype(mx.float32)
    out = np.array(ngram_embedding(mx.array(ids), table, spec, impl="fused")).astype(np.int64)
    assert np.array_equal(out[..., 0] * 4096 + out[..., 1], ngram_ids_numpy(ids, spec)[..., 0])


def test_embedding_rejects_a_short_table_and_bad_impl():
    spec = _small()
    ids = mx.array([[1, 2, 3]])
    with pytest.raises(ValueError, match="rows"):
        ngram_embedding(ids, mx.zeros((spec.total_rows - 1, 4)), spec)
    with pytest.raises(ValueError, match="impl"):
        ngram_embedding(ids, mx.zeros((spec.total_rows, 4)), spec, impl="cpu")


# ── row-sparse training of the table ─────────────────────────────────────────

def test_compact_rows_and_delta_training_equal_dense_training():
    spec = _small(vocab_size_base=53)
    rng = np.random.default_rng(4)
    ids = rng.integers(0, 500, (3, 24))
    table = mx.array(rng.standard_normal((spec.table_rows(), 5)).astype(np.float32))
    cot = mx.array(rng.standard_normal((3, 24, spec.heads * 5)).astype(np.float32))

    rows, inverse = ngram_compact_rows(ids, spec)
    want = ngram_ids_numpy(ids, spec)
    assert np.array_equal(rows, np.unique(want)) and np.array_equal(rows[inverse], want)
    assert len(rows) < spec.table_rows()

    delta = mx.zeros((len(rows), 5))
    out = ngram_embedding_delta(mx.array(ids), table, delta, mx.array(inverse), spec)
    assert np.array_equal(np.array(out), np.array(ngram_embedding(mx.array(ids), table, spec)))

    # the gradient on the compact delta is the dense table gradient, restricted to the touched rows
    g_delta = mx.grad(lambda d: mx.sum(
        ngram_embedding_delta(mx.array(ids), table, d, mx.array(inverse), spec) * cot))(delta)
    g_dense = mx.grad(lambda t: mx.sum(ngram_embedding(mx.array(ids), t, spec) * cot))(table)
    assert np.allclose(np.array(g_delta), np.array(g_dense)[rows], atol=1e-5)
    untouched = np.setdiff1d(np.arange(spec.table_rows()), rows)
    assert not np.array(g_dense)[untouched].any()

    # one SGD step on the delta, merged, is one SGD step on the table
    merged = ngram_merge_delta(table, rows, -0.1 * g_delta)
    assert np.allclose(np.array(merged), np.array(table - 0.1 * g_dense), atol=1e-6)
