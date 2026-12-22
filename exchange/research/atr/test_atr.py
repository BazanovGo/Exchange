"""Проверки: причинность признаков, формулы ATR, сохранение TR на нулевом рынке, поведение ядра стратегий."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402


def toy(n=3000, seed=0, tf="M10"):
    r = np.random.default_rng(seed); vol = np.exp(np.cumsum(r.normal(0, .05, n)) * .3) * 1e-3
    c = 50 * np.exp(np.cumsum(r.normal(0, vol))); o = np.r_[c[0], c[:-1]] * np.exp(r.normal(0, vol / 5))
    h = np.maximum(o, c) * np.exp(np.abs(r.normal(0, vol / 2))); l = np.minimum(o, c) * np.exp(-np.abs(r.normal(0, vol / 2)))
    t = pd.date_range("2024-01-01", periods=n, freq="10min")
    return lib.Bars("BR", tf, t, o, h, l, c, r.integers(1, 99, n) * 1., c, np.zeros(n, bool))


def cut(b, k):
    return lib.Bars(b.ticker, b.tf, b.t[:k], *(getattr(b, a)[:k] for a in ("o", "h", "l", "c", "v", "raw", "roll")))


def test_features_causal():
    b = toy(); full = lib.features(b)
    for k in (1500, 2222):
        part = lib.features(cut(b, k))
        pd.testing.assert_frame_equal(full.iloc[:k], part, check_exact=False, rtol=1e-3, atol=2e-3, check_freq=False)


def test_all_features_described():
    assert set(lib.features(toy(600)).columns) == set(lib.ATR_FEATURES) | set(lib.BASE_FEATURES)


@pytest.mark.parametrize("p", [2, 14, 50])
def test_atr_smoothing(p):
    b = toy(400); tr = lib.true_range(b.h, b.l, b.c); s = pd.Series(tr)
    np.testing.assert_allclose(lib.smooth(tr, p, 1)[p:], s.rolling(p).mean()[p:], rtol=1e-9)
    w = np.arange(1, p + 1)
    np.testing.assert_allclose(lib.smooth(tr, p, 3)[p:], s.rolling(p).apply(lambda z: (z * w).sum() / w.sum())[p:], rtol=1e-9)
    y = lib.smooth(tr, p, 0); np.testing.assert_allclose(y[p + 5], y[p + 4] * (1 - 1 / p) + tr[p + 5] / p)


def test_mirror_keeps_true_range_kills_drift():
    b = toy(); m = lib.mirror(b, np.random.default_rng(1))
    a, z = (lib.true_range(q.h, q.l, q.c) / np.r_[q.o[0], q.c[:-1]] for q in (b, m))
    assert np.abs(a[1:] / z[1:] - 1).max() < 0.03
    np.testing.assert_allclose(np.abs(np.diff(np.log(b.c))), np.abs(np.diff(np.log(m.c))), atol=1e-12)
    assert (m.h >= np.maximum(m.o, m.c) - 1e-9).all() and (m.l <= np.minimum(m.o, m.c) + 1e-9).all()


def test_forward_and_race():
    b = toy(500); hor = np.array([1, 5, 20]); f = lib.forward(b.h, b.l, b.c, hor); x = np.log(b.c)
    np.testing.assert_allclose(f[0, 1, 100], x[105] - x[100], rtol=1e-4)
    np.testing.assert_allclose(f[3, 2, 100], max(0, np.log(b.h[101:121]).max() - x[100]), rtol=1e-4)
    assert np.isnan(f[0, 2, 490])


def test_race_is_fair_on_martingale():
    r = np.random.default_rng(3); c = np.exp(np.cumsum(r.normal(0, .01, 200_000)))
    s = np.ones(len(c), np.int8); y, g, _ = lib.race(c, s, np.full(len(c), .03), np.full(len(c), .03), 300)
    y, g = y[::50], g[::50]; ok = np.abs(y) == 1
    assert abs((y[ok] == 1).mean() - .5) < .03 and abs(np.nanmean(g)) < 2e-3


def test_dc_causal():
    x = np.log(toy().c); a = lib.dc_state(x, .01); z = lib.dc_state(x[:1000], .01)
    for p, q in zip(a, z):
        np.testing.assert_array_equal(p[:1000], q)


def test_fdr():
    p = np.r_[np.full(5, 1e-6), np.linspace(.1, 1, 95)]; q = lib.fdr_by(p, dep=False)
    assert (q[:5] < 1e-4).all() and (q[5:] > .05).all()


def _slow(o, h, l, c, sig, a, sl, tp, tr, tmax):
    """Независимая прямолинейная реализация ядра (без роллов и выходов по сигналу) для сверки."""
    res = []; pos = None
    for i in range(1, len(c)):
        if pos and (sig[i - 1] == -pos["d"] or i - pos["i"] >= tmax):
            res.append(pos["d"] * (o[i] - pos["p"]) / pos["p"]); pos = None
        if not pos and sig[i - 1] and a[i - 1] > 0:
            pos = {"d": sig[i - 1], "p": o[i], "a": a[i - 1], "i": i, "b": o[i]}
        if pos:
            d = pos["d"]; worst, good = (l[i], h[i]) if d > 0 else (h[i], l[i])
            stop = max(d * pos["p"] - sl * pos["a"], d * pos["b"] - tr * pos["a"]); goal = d * pos["p"] + tp * pos["a"]
            px = None; first = pos["i"] == i
            if d * worst <= stop:
                px = d * min(stop, d * o[i]) if not first else d * stop
            elif d * good >= goal:
                px = d * max(goal, d * o[i]) if not first else d * goal
            if px is not None:
                res.append(d * (px - pos["p"]) / pos["p"]); pos = None
            else:
                pos["b"] = d * max(d * pos["b"], d * good)
    return res


@pytest.mark.parametrize("sl,tp,tr,tmax", [(2, 3, 1e9, 50), (1e9, 1e9, 3, 10 ** 9), (1.5, 1e9, 2.5, 20)])
def test_kernel_matches_plain_python(sl, tp, tr, tmax):
    import strat
    b = toy(2500, 5); a = np.nan_to_num(lib.atr(b)); r = np.random.default_rng(0)
    sig = r.choice([0, 0, 0, 0, 0, 0, 1, -1], b.n).astype(np.int8); z = np.zeros(b.n, bool)
    out, tl = strat.simulate(b.o, b.h, b.l, b.c, z, np.zeros(b.n), np.zeros(b.n, np.int64), 1, sig, z, z, a,
                             float(sl), float(tp), float(tr), tmax, np.ones(b.n), True)
    slow = _slow(b.o, b.h, b.l, b.c, sig, a, sl, tp, tr, tmax)
    np.testing.assert_allclose([q[3] for q in tl][:len(slow)], slow, atol=1e-10)
    assert abs(len(tl) - len(slow)) <= 1 and out[:, 3].sum() >= len(slow)


def test_signals_causal():
    import strat
    b = toy(2500, 6, "M15"); k = 1700; c1, c2 = strat.Ctx(b), strat.Ctx(cut(b, k))
    for cls in strat.GRID:
        if cls in ("exits",):      # режим fixed берёт медиану ATR на IS — константа, заданная до OOS
            continue
        g = strat.grid(cls)
        for p in g[::max(1, len(g) // 12)]:
            u, v = strat.build(c1, cls, p), strat.build(c2, cls, p)
            np.testing.assert_array_equal(u[0][:k], v[0]); np.testing.assert_allclose(u[8][:k], v[8], rtol=1e-6)


def test_roll_schedule_causal_and_monotone():
    d = pd.bdate_range("2024-01-01", periods=30); con = {}
    for j, (k, v) in enumerate({"BRG4": np.r_[np.full(15, 100), np.full(5, 10)], "BRH4": np.r_[np.full(15, 10), np.full(15, 200)]}.items()):
        con[k] = pd.DataFrame({"volume": v.astype(float)}, index=d[:len(v)])
    act, _ = lib.roll_schedule(con)
    assert (act.iloc[:17] == "BRG4").all() and (act.iloc[17:] == "BRH4").all()   # два дня подтверждения, затем переход


def test_causal_slope_equals_ols(monkeypatch):
    """Среднее вкладов блоков в causal.py равно обычному наклону МНК цели по перцентилю признака."""
    import causal
    b = toy(20_000); monkeypatch.setattr(lib, "load", lambda t, tf: b); ids, C = causal.one(("BR", "M10", None))[0]
    F = lib.features(b); m = b.period == 0; f = "atr_z100"; k = causal.TG.index(("cont", 5)); v = F[f].to_numpy(float)
    g = (np.searchsorted(np.nanquantile(v[m], np.arange(1, 100) / 100), v, side="right") + .5) / 100; g[~np.isfinite(v)] = np.nan
    fw = lib.forward(b.h, b.l, b.c, causal.H); x = np.log(b.c); s = np.sign(x - lib.lag(x, 20)); z = np.clip(fw[0] / (np.exp(F.natr.to_numpy(float)) * np.sqrt(causal.H)[:, None]), -8, 8)
    ok = m & np.isfinite(g) & np.isfinite(z * s).all(0) & np.isfinite(fw[2]).all(0); y = (z[3] * s)[ok]
    assert C[:, causal.NAMES.index(f), k].mean() == pytest.approx(np.polyfit(g[ok], y, 1)[0], rel=.02, abs=1e-3)
