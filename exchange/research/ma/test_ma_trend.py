"""Проверки: формулы средних, движок против последовательного эталона, причинность, тождества."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import ma_core as K  # noqa: E402
import ma_grid as GR  # noqa: E402

lib = K.lib


def toy(n=2500, seed=0):
    r = np.random.default_rng(seed); c = 50 * np.exp(np.cumsum(r.normal(0, 2e-3, n))); o = np.r_[c[0], c[:-1]] * np.exp(r.normal(0, 4e-4, n))
    h = np.maximum(o, c) * np.exp(np.abs(r.normal(0, 1e-3, n))); w = np.minimum(o, c) * np.exp(-np.abs(r.normal(0, 1e-3, n)))
    return lib.Bars("BR", "H1", pd.date_range("2024-10-20", periods=n, freq="h"), o, h, w, c, r.integers(1, 99, n) * 1., c, r.random(n) < .004)


def cut(b, k):
    return lib.Bars(b.ticker, b.tf, b.t[:k], *(getattr(b, a)[:k] for a in ("o", "h", "l", "c", "v", "raw", "roll")))


@pytest.mark.parametrize("n", [2, 9, 40])
def test_definitions(n):
    b = toy(600); t = 500; x = b.c[t - n + 1:t + 1]; v = b.v[t - n + 1:t + 1]; w = np.arange(1, n + 1)
    assert np.isclose(K.ma(b, n, "SMA")[t], x.mean()); assert np.isclose(K.ma(b, n, "WMA")[t], x @ w / w.sum()); assert np.isclose(K.ma(b, n, "VWMA")[t], x @ v / v.sum())
    m = (n + 1) // 2; q = np.convolve(np.ones(m) / m, np.ones(n + 1 - m) / (n + 1 - m)); assert len(q) == n and np.isclose(K.ma(b, n, "TMA")[t], x @ q)
    e = pd.Series(b.c).ewm(span=n, adjust=False).mean().to_numpy(); assert np.isclose(K.ma(b, n, "EMA")[-1], e[-1], rtol=1e-6)


@pytest.mark.parametrize("kind", K.TYPES)
def test_causal(kind):
    b = toy(1200); np.testing.assert_allclose(K.ma(b, 20, kind)[:900], K.ma(cut(b, 900), 20, kind), rtol=1e-9)


def test_scan_equals_sequential_reference():
    b = toy(); P = [1, 3, 10, 40]; G, C, S = GR.run(b, P); mon = K.month(b); cst = K.cost(b)
    for a, kind in enumerate(K.TYPES):
        for q, (i, j) in enumerate(GR.pairs(len(P))):
            f, s = K.ma(b, P[i], kind), K.ma(b, P[j], kind); g, c, k, p = np.zeros(144), np.zeros(144), 0, 0
            for t in range(1, b.n - 1):
                z = 0 if np.isnan(f[t - 1] + s[t - 1]) else int(np.sign(f[t - 1] - s[t - 1])) or p
                n = abs(z - p) + (2 * abs(z) if b.roll[t] else 0); p = z; k += n; c[mon[t]] += n * cst[t]; g[mon[t]] += p * np.log(b.o[t + 1] / b.o[t])
            np.testing.assert_allclose(G[a, q].sum(0), g, atol=1e-5); np.testing.assert_allclose(C[a, q].sum(0), c, atol=1e-5); assert S[a, q].sum() == k
            z = K.pnl(b, K.hold_sign(f - s)); np.testing.assert_allclose(z[0], g, atol=1e-9)


def test_slope_identities():
    """Наклон EMA и сторона цены — один сигнал; наклон SMA(n) — это моментум за n баров."""
    b = toy(); e = K.ma(b, 30, "EMA"); s = K.ma(b, 30, "SMA"); t = np.arange(100, b.n)
    assert (np.sign(e[t] - e[t - 1]) == np.sign(b.c[t] - e[t])).all(); np.testing.assert_allclose(s[t] - s[t - 1], (b.c[t] - b.c[t - 30]) / 30, atol=1e-9)


def test_published_signal_equals_research_positions():
    import ma_final
    import trend_ma
    b = toy(); q = pd.DataFrame(dict(high=b.h, low=b.l, close=b.c), index=b.t); np.testing.assert_allclose(trend_ma.trend_signal(q).to_numpy(), ma_final.canon(b, .5), atol=1e-12); assert trend_ma.PAIRS == K.CANON
    assert trend_ma.contracts(1, 1_000_000, .1, 100, 10) == 300 and trend_ma.contracts(-.5, 1_000_000, .1, 100, 10) == -150


def test_filters_causal():
    import ma_filters as F
    b = toy(2000); c = cut(b, 1500); u, v = F.variants(b, F.context(b), 5, 40), F.variants(c, F.context(c), 5, 40)
    for k in set(F.NAMES) - {"er", "volt"}:                      # у них масштаб — медиана по IS
        np.testing.assert_allclose(u[k][:1500], v[k], err_msg=k)
    np.testing.assert_array_equal(u["base"], F.machine(u["base"], *([np.ones(b.n, bool)] * 2), b.c, b.l, b.h, np.ones(b.n), b.c, 1e9, 1e9, 1e9, 10**9, False))


def test_zigzag_and_trades():
    import ma_final
    import ma_trends
    assert ma_trends.zigzag(np.array([0, 1, 2, 3, 2.5, 1.5, 1, 2, 4.]), 1.).tolist() == [0, 3, 6, 8]
    b = toy(); y = K.hold_sign(K.ma(b, 5, "EMA") - K.ma(b, 40, "EMA")); d = ma_final.trades(b, y); z = K.pnl(b, y)
    assert abs(d.net.sum() - (z[0] - z[1]).sum()) < 5e-3
