"""Проверки: движок перебора против последовательного эталона, формула RSI, тождества, причинность, дивергенции."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import engine as E  # noqa: E402
import feats  # noqa: E402
import pairs  # noqa: E402
from osc import lib, rsi, series  # noqa: E402


def toy(n=3000, seed=0, tf="H1"):
    r = np.random.default_rng(seed); c = 50 * np.exp(np.cumsum(r.normal(0, 2e-3, n))); o = np.r_[c[0], c[:-1]] * np.exp(r.normal(0, 4e-4, n)); h = np.maximum(o, c) * np.exp(np.abs(r.normal(0, 1e-3, n))); w = np.minimum(o, c) * np.exp(-np.abs(r.normal(0, 1e-3, n)))
    b = lib.Bars("BR", tf, pd.date_range("2023-01-01", periods=n, freq="h"), o, h, w, c, r.integers(1, 99, n) * 1., c, r.random(n) < .003); b.mir = True; return b


def cut(b, k):
    z = lib.Bars(b.ticker, b.tf, b.t[:k], *(getattr(b, a)[:k] for a in ("o", "h", "l", "c", "v", "raw", "roll"))); z.mir = True; return z


@pytest.fixture(scope="module")
def scanned():
    b = toy(); x = E.levels(rsi(b, 5)); lo = np.log(b.o); q = np.arange(b.n) * E.NQ // b.n
    return x, lo, q, b.roll, {m: E.scan(x, lo, q, b.roll, E.act(m)) for m in E.MASKS}


@pytest.mark.parametrize("U,L", [(70, 30), (30, 70), (50, 50), (99, 1), (41, 42), (62, 61), (5, 95)])
def test_engine_equals_sequential_reference(scanned, U, L):
    x, lo, q, roll, S = scanned; rng = np.random.default_rng(U * 100 + L); M = E.mechanics()
    for i in rng.choice(len(M), 40, replace=False):
        m, a = M[i]; w, v = E.weights(m, a); R, N = S[m]; full = [None] * 4
        for e, y in zip(m, a):
            full[e] = y
        g, s = E.reference(x, lo, q, roll, U, L, full)
        np.testing.assert_allclose(np.einsum("qe,e->q", R[..., U - 1, L - 1], w), g, atol=2e-5); np.testing.assert_allclose(np.einsum("qef,ef->q", N[..., U - 1, L - 1], v), s, atol=1e-4)


def test_mechanics_catalogue():
    assert len(E.mechanics()) == 150 and len(set(E.mechanics())) == 150


@pytest.mark.parametrize("n", [2, 14, 100])
def test_rsi_definition(n):
    b = toy(800); d = np.diff(b.c); g, w = np.maximum(d, 0), np.maximum(-d, 0); a, z = g[:n].mean(), w[:n].mean(); y = np.full(b.n, np.nan); y[n] = 100 * a / (a + z)
    for i in range(n, len(d)):
        a, z = (a * (n - 1) + g[i]) / n, (z * (n - 1) + w[i]) / n; y[i + 1] = 100 * a / (a + z)
    np.testing.assert_allclose(rsi(b, n), y, atol=1e-8)


def test_rsi_is_normalised_distance_to_ema():
    """RSI(n) = 50 + 50·(C − EMA(2n−1)) / ((n − 1)·средний |ΔC|): после затухания начальных значений — точное равенство."""
    n = 14; b = toy(4000); e = np.empty(b.n); a = np.zeros(b.n); e[0] = b.c[0]
    for i in range(1, b.n):
        e[i] = e[i - 1] + (b.c[i] - e[i - 1]) / n; a[i] = a[i - 1] + (abs(b.c[i] - b.c[i - 1]) - a[i - 1]) / n
    np.testing.assert_allclose(rsi(b, n)[1000:], (50 + 50 * (b.c - e) / ((n - 1) * a + 1e-300))[1000:], atol=1e-6)


@pytest.mark.parametrize("spec", ["rma", "sma", "ema", "wma", "hma", "kama", "dema", "tema", "src:hl2", "src:log", "pct:100", "sm:9", "stoch:14"])
def test_oscillators_causal_and_bounded(spec):
    b = toy(1200); x = series(b, 14, spec); y = series(cut(b, 900), 14, spec); np.testing.assert_allclose(x[:900], y, atol=1e-7); z = x[np.isfinite(x)]; assert len(z) > 500 and z.min() >= 0 and z.max() <= 100 + 1e-9


def test_features_causal_and_described():
    b = toy(2500); f, _ = feats.features(b); g, _ = feats.features(cut(b, 1800)); assert set(f) == set(feats.NAME)
    for k in set(f) - {"div20"}:                               # в div20 масштаб — константа по первой половине ряда
        np.testing.assert_allclose(f[k][:1700], g[k][:1700], atol=1e-5, rtol=1e-5, err_msg=k)


def test_divergence_known_only_after_confirmation():
    p = np.r_[np.linspace(10, 5, 11), np.linspace(5.3, 8, 10), np.linspace(7.7, 4, 12), np.linspace(4.3, 9, 15)]; r = np.full(len(p), 50.); r[10], r[32] = 20., 35.; C, K = feats.pivots_div(p, r, np.ones(len(p)), 5, 3, 5, 60, 2., .25)
    assert C[35] == 1 and (C != 0).sum() == 1 and not K.any()


def test_pairs_engine():
    b = toy(1500); A, B = rsi(b, 5).astype(np.float32), rsi(b, 20).astype(np.float32); lo = np.log(b.o); q = np.zeros(b.n, np.int64); G, N = pairs.run(A, B[None], lo, q, b.roll, False)
    pos = np.zeros(b.n); c = 0
    for t in range(b.n - 1):
        d = A[t] - B[t]; c = int(np.sign(d)) if np.isfinite(d) and abs(d) > 1e-9 else c; pos[t + 1] = c
    assert abs(G.sum() - (pos[1:-1] * np.diff(lo)[1:]).sum()) < 1e-4 and abs(N.sum() - (np.abs(np.diff(pos)).sum() + 2 * (np.abs(pos[:-1]) * b.roll[1:]).sum())) <= 2
