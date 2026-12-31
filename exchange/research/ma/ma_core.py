"""Средние, движок перебора и портфель. Позиция решается на закрытии бара t и действует с открытия t+1."""
import os
import sys
from pathlib import Path

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "rsi"))
from osc import _kama, lib  # noqa: E402  (osc сам подключает ../atr/lib.py)

RES = HERE / "results"
WORK = Path(os.environ.get("MA_WORK", HERE / "work"))
TFS = ("M5", "M15", "H1", "H4", "D1")
TYPES = ("SMA", "EMA", "WMA", "HMA", "DEMA", "TEMA", "KAMA", "VWMA", "TMA")
T, O0 = 144, 120                                   # месяцы 2015-01..2026-12; 2025-01
WIN = {"is": slice(0, 120), "oos": slice(120, 132), "ctrl": slice(132, 144), "post": slice(120, 144)}
CANON = [(f, s) for s in (10, 20, 40, 80, 160, 320) for f in (1, 3, 5, 10, 20, 40, 80) if s >= 4 * f]


def periods(tf):
    top = 250 if tf == "D1" else 500
    p, x = [1], 1
    while x < top:
        x = max(x + 1, int(x * 1.06)); p.append(min(x, top))
    return p


def ma(b, n, kind):
    c = b.c
    if n == 1:
        return c.copy()
    s = lambda x, p, k: lib.smooth(x, max(int(p), 1), k)
    if kind == "SMA":
        return s(c, n, 1)
    if kind == "EMA":
        return s(c, n, 2)
    if kind == "WMA":
        return s(c, n, 3)
    if kind == "HMA":
        return s(2 * s(c, n // 2, 3) - s(c, n, 3), round(n ** .5), 3)
    if kind in ("DEMA", "TEMA"):
        e = s(c, n, 2); f = s(e, n, 2)
        return 2 * e - f if kind == "DEMA" else 3 * e - 3 * f + s(f, n, 2)
    if kind == "KAMA":
        return _kama(c, n)
    if kind == "VWMA":
        return s(c * b.v, n, 1) / np.maximum(s(b.v, n, 1), 1e-9)
    if kind == "TMA":
        m = (n + 1) // 2
        return s(s(c, m, 1), n + 1 - m, 1)
    raise ValueError(kind)


def month(b):
    return np.asarray((b.t.year - 2015) * 12 + b.t.month - 1).astype(np.int64)


def cost(b):
    return lib.TICK[b.ticker] / b.raw + 1e-4       # одна сторона, доля цены


@njit(cache=True, fastmath=False)
def scan(M, ij, lo, mon, roll, cst):
    """Все пары (i, j): позиция = знак(M[i] − M[j]). → валовой результат, издержки (пара, Long/Short, месяц), стороны (пара, IS/после)."""
    n = len(lo); m = len(ij)
    G = np.zeros((m, 2, 144), np.float32); C = np.zeros((m, 2, 144), np.float32); K = np.zeros((m, 2), np.float32)
    for q in range(m):
        F, S = M[ij[q, 0]], M[ij[q, 1]]; p = 0
        for t in range(1, n - 1):
            d = F[t - 1] - S[t - 1]; z = 1 if d > 0 else (-1 if d < 0 else (p if d == 0 else 0)); a = mon[t]
            if z != p:
                w = 1 if a >= 120 else 0
                if p:
                    C[q, 0 if p > 0 else 1, a] += cst[t]; K[q, w] += 1
                if z:
                    C[q, 0 if z > 0 else 1, a] += cst[t]; K[q, w] += 1
                p = z
            if p:
                k = 0 if p > 0 else 1
                G[q, k, a] += p * (lo[t + 1] - lo[t])
                if roll[t]:
                    C[q, k, a] += 2 * cst[t]; K[q, 1 if a >= 120 else 0] += 2
    return G, C, K


def pnl(b, y, delay=0):
    """Любая (в том числе дробная) позиция y → помесячно валовой результат, издержки, стороны."""
    p = np.r_[np.zeros(1 + delay), np.nan_to_num(y)[:b.n - 1 - delay]]; g = np.r_[p[:-1] * np.diff(np.log(b.o)), 0]
    s = np.abs(np.diff(p, prepend=0)) + 2 * np.abs(p) * b.roll; m = month(b)
    return np.stack([np.bincount(m, w, T) for w in (g, s * cost(b), s)])


@njit(cache=True)
def hold_sign(d):
    y = np.zeros(len(d)); p = 0.
    for t in range(len(d)):
        p = 1. if d[t] > 0 else (-1. if d[t] < 0 else (p if d[t] == 0 else 0.)); y[t] = p
    return y


def sigma(t):
    b = lib.load(t, "D1"); r = np.diff(np.log(b.c), prepend=np.nan); m = b.t < lib.OOS
    return float(np.nanstd(r[m] if m.sum() > 200 else r) * 21 ** .5)


def active(t):
    b = lib.load(t, "D1"); return np.bincount(month(b), minlength=T) > 0


SG = {t: sigma(t) for t in lib.INST}
ACT = {t: active(t) for t in lib.INST}


def portfolio(X):
    """{инструмент: (..., месяц)} → среднее доступных инструментов CORE при 3% месячной волатильности каждого."""
    k = np.sum([ACT[t] for t in lib.CORE], 0); return sum(X[t] * (.03 / SG[t]) * ACT[t] for t in lib.CORE) / k


def sharpe(x):
    s = x.std(-1, ddof=1); return np.where(s > 1e-9, x.mean(-1) / np.maximum(s, 1e-12) * 12 ** .5, 0.)


def tstat(x):
    return sharpe(x) * (x.shape[-1] / 12) ** .5


def ci(x, B=2000, block=4, seed=0):
    n = len(x); r = np.random.default_rng(seed); st = r.random((B, n)) < 1 / block; st[:, 0] = True
    g = np.maximum.accumulate(np.where(st, np.arange(n), 0), 1); s = r.integers(0, n, (B, n))
    return np.quantile(sharpe(x[(np.take_along_axis(s, g, 1) + np.arange(n) - g) % n]), (.025, .975))


def don(b, n):
    """Пробой канала Дончиана, всегда в рынке, — главный соперник."""
    h, w = lib.lag(lib.r_extreme(b.h, n, 1.0)[0], 1), lib.lag(lib.r_extreme(b.l, n, -1.0)[0], 1)
    return hold(np.where(b.c > h, 1., np.where(b.c < w, -1., 0.)))


@njit(cache=True)
def hold(e):
    y = np.zeros(len(e)); p = 0.
    for t in range(len(e)):
        if e[t] != 0:
            p = e[t]
        y[t] = p
    return y
