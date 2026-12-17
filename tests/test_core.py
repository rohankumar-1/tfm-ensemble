"""Unit tests (numpy-only). Run: python tests/test_core.py   (or pytest)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tfmens import aggregate as agg  # noqa: E402
from tfmens.metrics import all_metrics  # noqa: E402
from tfmens.models import CentroidModel  # noqa: E402
from tfmens.scoring import passes_per_member, prequential_blocks, score_member, stratified_folds, stratified_order  # noqa: E402
from tfmens.views import ViewFitter, ViewSpec, haar_rotation, make_view_specs, partial_rotation, column_variance_spread  # noqa: E402
from tfmens.run import dedupe_specs  # noqa: E402


def test_rotation_orthogonal():
    Q = haar_rotation(8, 0)
    assert np.allclose(Q @ Q.T, np.eye(8), atol=1e-10)


def test_views_shapes_and_whitening():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 20)) @ rng.standard_normal((20, 20))
    f = ViewFitter(X)
    v = f.fit(ViewSpec(8, True, -1))
    Z = v.transform(X)
    assert Z.shape == (50, 8)
    assert np.allclose(np.cov(Z.T), np.eye(8), atol=1e-4)          # whitened on the context
    v2 = f.fit(ViewSpec(8, True, 3))
    assert np.allclose(np.cov(v2.transform(X).T), np.eye(8), atol=1e-4)  # rotation keeps whiteness
    assert f.fit(ViewSpec(100, False, -1)).d_eff == 20               # capped
    assert len(make_view_specs([8, 16], [False, True], 3)) == 16


def test_partial_rotation_interpolates():
    for m in (0.0, 0.3, 1.0):
        R = partial_rotation(16, 0, m)
        assert np.allclose(R @ R.T, np.eye(16), atol=1e-10)
    assert np.allclose(partial_rotation(16, 0, 0.0), np.eye(16), atol=1e-10)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 64)) * (np.arange(1, 65) ** -0.8)
    f = ViewFitter(X)
    cv = [column_variance_spread(f.fit(ViewSpec(32, False, r, m)), X)
          for r, m in [(-1, 1.0), (0, 0.3), (0, 1.0)]]
    assert cv[0] > cv[1] > cv[2]                                      # identity > partial > Haar


def test_dedupe_capped_dims():
    X = np.random.default_rng(0).standard_normal((20, 50))
    f = ViewFitter(X)
    specs = make_view_specs([16, 32, 256], [False], 1, mixes=[1.0])  # d=32 and 256 both cap at 19
    assert len(specs) == 6 and len(dedupe_specs(f, specs)) == 4
    assert len(make_view_specs([8], [False, True], 2, mixes=[1.0, 0.3], whiten_rotations=False)) == 1 + 4 + 1


def test_blocks_and_folds():
    assert prequential_blocks(40, 16) == [(16, 32), (32, 40)]
    y = np.repeat(np.arange(4), 5)
    o = stratified_order(y, np.random.default_rng(0))
    assert set(y[o[:4]]) == {0, 1, 2, 3}
    f = stratified_folds(y, 5, np.random.default_rng(0))
    assert all((y[f == k].size == 4) for k in range(5))


def test_scoring_no_leakage_and_counts():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((60, 5)); y = np.repeat(np.arange(3), 20); X[:, 0] += y * 2
    m = CentroidModel()
    cfg = {"prequential": {"n0": 16, "orderings": 2}, "kfold": {"k": 5}}
    s = score_member(m, X, y, 3, cfg, seed=0)
    assert s["oof"].shape == (60, 3) and np.allclose(s["oof"].sum(1), 1)
    assert s["L_kfold"] > 0 and s["L_preq"] > 0
    assert s["preq_curve"].shape == s["preq_ctx_sizes"].shape == (len(prequential_blocks(60, 16)),)
    assert m.n_calls == passes_per_member(60, 3, cfg) - 1             # minus the final prediction

    # Leakage check: a model that "copies" labels of identical context rows must NOT get perfect OOF scores
    class Copy(CentroidModel):
        def _predict(self, xc, yc, xq, seed):
            d = ((xq[:, None] - xc[None]) ** 2).sum(-1)
            P = np.zeros((len(xq), 3)); P[np.arange(len(xq)), yc[d.argmin(1)]] = 1
            return P, np.arange(3)
    Xn = rng.standard_normal((60, 5))                                  # pure noise features
    s2 = score_member(Copy(eps=1e-3), Xn, y, 3, cfg, seed=0)
    assert np.exp(s2["ll_kfold"]).mean() < 0.9                       # would be 1.0 if rows were in their own context


def test_missing_class_floor():
    m = CentroidModel(eps=1e-3)
    X = np.random.default_rng(0).standard_normal((10, 3))
    P = m.predict_proba(X[:6], np.array([0, 0, 0, 1, 1, 1]), X[6:], 3)
    assert P.shape == (4, 3) and np.allclose(P.sum(1), 1) and (P[:, 2] > 0).all()


def test_aggregation_rules():
    L = np.array([10.0, 12.0, 30.0])
    w = agg.pseudo_bma(L, 1.0)
    assert np.isclose(w.sum(), 1) and w[0] > w[1] > w[2]
    assert np.allclose(agg.pseudo_bma(L, 1e9), 1 / 3, atol=1e-6)     # huge tau -> uniform
    p_true = np.array([[0.9] * 20, [0.5] * 20, [0.2] * 20])
    assert np.argmax(agg.stacking(p_true)) == 0
    g = agg.greedy(p_true, 10)
    assert np.isclose(g.sum(), 1) and g[0] == 1.0
    ll = np.log(p_true)
    wp = agg.pseudo_bma_plus(ll, 200)
    assert np.isclose(wp.sum(), 1) and wp[0] > 0.9
    gt = agg.greedy(np.ones((4, 10)) * 0.5, 8)                     # exact ties -> spread, not all on member 0
    assert np.allclose(gt, 0.25)
    # stacking should combine complementary members
    a = np.r_[np.full(10, 0.95), np.full(10, 0.05)]; b = a[::-1]
    ws = agg.stacking(np.stack([a, b]))
    assert np.allclose(ws, 0.5, atol=0.05)


def test_metrics():
    P = np.array([[0.9, 0.1], [0.2, 0.8]]); y = np.array([0, 1])
    m = all_metrics(P, y)
    assert m["acc"] == 1.0 and m["nll"] < 0.25


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
