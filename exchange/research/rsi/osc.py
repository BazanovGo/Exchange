"""Осцилляторы семейства RSI: все возвращают ряд в [0, 100], значение на баре t использует бары ≤ t."""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "atr"))          # вторым: в atr есть одноимённые causal, ml, export
import lib  # noqa: E402
from numba import njit  # noqa: E402

RES = HERE / "results"
WORK = Path(os.environ.get("RSI_WORK", HERE / "work"))
KIND = {"rma": 0, "sma": 1, "ema": 2, "wma": 3}


@njit(cache=True)
def _kama(x, p):
    n = len(x); y = np.full(n, np.nan); v = 0.0
    if n <= p:
        return y
    y[p] = x[1:p + 1].mean()
    for i in range(1, p + 1):
        v += abs(x[i] - x[i - 1])
    for i in range(p + 1, n):
        v += abs(x[i] - x[i - 1]) - abs(x[i - p] - x[i - p - 1])
        e = abs(x[i] - x[i - p]) / v if v > 1e-18 else 0.0
        a = (min(e, 1.0) * (2 / 3 - 2 / (p + 1)) + 2 / (p + 1)) ** 2 if p > 2 else 4 / 9
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    return y


def avg(x, p, how):
    if how in KIND:
        return lib.smooth(x, p, KIND[how])
    if how == "kama":
        return np.r_[np.nan, _kama(x[1:], p)]
    e = lib.smooth(x, p, 2)
    if how == "dema":
        return 2 * e - lib.smooth(e, p, 2)
    if how == "tema":
        f = lib.smooth(e, p, 2); return 3 * e - 3 * f + lib.smooth(f, p, 2)
    if how == "hma":
        return lib.smooth(2 * lib.smooth(x, max(p // 2, 1), 3) - lib.smooth(x, p, 3), max(int(round(p ** .5)), 1), 3)
    raise ValueError(how)


def source(b, src):
    return {"close": b.c, "open": b.o, "high": b.h, "low": b.l, "hl2": (b.h + b.l) / 2, "hlc3": (b.h + b.l + b.c) / 3,
            "ohlc4": (b.o + b.h + b.l + b.c) / 4, "log": np.log(b.c), "pct": b.c}[src]


def parts(b, n, how="rma", src="close", n2=None):
    """Average Gain и Average Loss. У HMA, DEMA и TEMA веса бывают отрицательны: оценки обрезаются снизу нулём."""
    p = source(b, src); d = np.diff(p, prepend=np.nan)
    if src == "pct":
        d = d / np.r_[np.nan, p[:-1]]
    g, s = avg(np.maximum(d, 0), n, how), avg(np.maximum(-d, 0), n2 or n, how)
    return (np.maximum(g, 0), np.maximum(s, 0)) if how in ("hma", "dema", "tema") else (g, s)


def rsi(b, n, how="rma", src="close", n2=None):
    """Нет движения (AG = AL = 0) → 50."""
    g, s = parts(b, n, how, src, n2); t = g + s
    with np.errstate(all="ignore"):
        return np.where(t > 1e-9 * np.nanmean(t), np.clip(100 * g / t, 0, 100), np.where(np.isfinite(t), 50.0, np.nan))


def series(b, n, spec):
    """spec: 'rma', 'sma', …, 'src:hl2', 'pct:250' (перцентиль RSI в окне), 'sm:5' (EMA от RSI), 'stoch:14'."""
    k, _, v = spec.partition(":")
    if k == "src":
        return rsi(b, n, src=v)
    if k in KIND or k in ("kama", "dema", "tema", "hma"):
        return rsi(b, n, k)
    x = rsi(b, n)
    if k == "pct":
        return lib.r_pct(x, int(v))
    if k == "sm":
        return lib.smooth(x, int(v), 2)
    if k == "stoch":
        hi, lo = lib.r_extreme(x, int(v), 1.0)[0], lib.r_extreme(x, int(v), -1.0)[0]
        return np.where(hi - lo > 1e-9, 100 * (x - lo) / np.where(hi - lo > 1e-9, hi - lo, 1), np.where(np.isfinite(hi), 50, np.nan))
    raise ValueError(spec)
