"""Девять классов стратегий на ATR, M5/M15/H1/H4. Сигнал — по закрытию бара t, исполнение — по открытию t+1.

Ядро считает валовой результат и число сторон (отдельно в б.п. и в тиках), помесячно и раздельно для Long и Short.
Издержки линейны, поэтому любая модель издержек накладывается потом без пересчёта. Стоп и цель внутри бара: при
касании обоих считается стоп; если открытие за уровнем — исполнение по открытию. Ролл позиции — две стороны."""
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

import lib

TF = ("M5", "M15", "H1", "H4")
INF = 1e9


@njit(cache=True)
def simulate(o, h, l, c, roll, tb, mon, nm, sig, exl, exs, a, sl, tp, tr, tmax, w, need_flat):
    """sig: +1/−1 вход (противоположный сигнал переворачивает), 0 — нет. exl/exs — выход из лонга/шорта по закрытию.
    sl, tp, tr — в единицах a на входе (INF — нет). w — вес позиции на входе. tb — тик в долях цены.
    → out[2 стороны, 4, nm]: валовой результат, стороны, стороны×тик, число сделок; список результатов сделок."""
    n = len(c); out = np.zeros((2, 4, nm)); tl = []
    pos = 0; ep = 0.0; ea = 0.0; ew = 0.0; ei = 0; best = 0.0; last = 0.0; k = 0
    acc = 0.0
    for i in range(1, n):
        m = mon[i]; s = sig[i - 1]
        if pos != 0:                                   # выход по открытию
            if (pos > 0 and exl[i - 1]) or (pos < 0 and exs[i - 1]) or s == -pos or i - ei >= tmax:
                g = pos * ew * (o[i] - last) / ep
                out[k, 0, m] += g; acc += g; out[k, 1, m] += ew; out[k, 2, m] += ew * tb[i]
                tl.append((float(ei), float(i), float(pos), acc, ew)); pos = 0
        if pos == 0 and s != 0 and a[i - 1] > 0:
            pos = s; ep = o[i]; ea = a[i - 1]; ew = w[i - 1]; ei = i; best = ep; last = ep; acc = 0.0
            k = 0 if pos > 0 else 1
            out[k, 1, m] += ew; out[k, 2, m] += ew * tb[i]; out[k, 3, m] += 1
        elif pos != 0 and roll[i]:
            out[k, 1, m] += 2 * ew; out[k, 2, m] += 2 * ew * tb[i]
        if pos != 0:
            st = -INF
            if sl < INF:
                st = pos * ep - sl * ea
            if tr < INF:
                st = max(st, pos * best - tr * ea)
            tg = pos * ep + tp * ea if tp < INF else INF * 10
            adv = pos * (l[i] if pos > 0 else h[i]); fav = pos * (h[i] if pos > 0 else l[i]); op = pos * o[i]; x = 0.0; hit = False
            if op <= st and ei != i:
                x = op; hit = True
            elif adv <= st:
                x = st; hit = True
            elif op >= tg and ei != i:
                x = op; hit = True
            elif fav >= tg:
                x = tg; hit = True
            if hit:
                g = ew * (x - pos * last) / ep; out[k, 0, m] += g; acc += g
                out[k, 1, m] += ew; out[k, 2, m] += ew * tb[i]
                tl.append((float(ei), float(i), float(pos), acc, ew)); pos = 0
            else:
                g = pos * ew * (c[i] - last) / ep; out[k, 0, m] += g; acc += g; last = c[i]
                best = max(best, h[i]) if pos > 0 else min(best, l[i])
    return out, tl


class Ctx:
    """Кэш индикаторов инструмента: одни и те же ряды нужны сотням конфигураций."""

    def __init__(self, b):
        self.b = b; self.m = {}; self.x = np.log(b.c); self.tr = lib.true_range(b.h, b.l, b.c)
        mo = np.asarray(b.t.year * 12 + b.t.month - 1); self.mon = (mo - mo[0]).astype(np.int64)
        self.months = pd.period_range(b.t[0].to_period("M"), b.t[-1].to_period("M"), freq="M")
        self.tb = lib.TICK[b.ticker] / b.raw; self.one = np.ones(b.n); self.no = np.zeros(b.n, bool)

    def get(self, key, fn):
        if key not in self.m:
            self.m[key] = fn()
        return self.m[key]

    def atr(self, p, k=0):
        return self.get(("atr", p, k), lambda: lib.smooth(self.tr, p, k))

    def ema(self, p):
        return self.get(("ema", p), lambda: lib.smooth(self.b.c, p, 2))

    def sma(self, p):
        return self.get(("sma", p), lambda: lib.smooth(self.b.c, p, 1))

    def don(self, p):
        def f():
            hi, lo = lib.r_extreme(self.b.h, p, 1.0)[0], lib.r_extreme(self.b.l, p, -1.0)[0]
            return lib.lag(hi, 1), lib.lag(lo, 1)
        return self.get(("don", p), f)

    def pct(self, p, w):
        return self.get(("pct", p, w), lambda: lib.r_pct(self.atr(p) / self.b.c, w))

    def filt(self, name):
        """Фильтры входа: ATR-состояния и их конкуренты без ATR; один и тот же вход при разных фильтрах — прямое
        сравнение добавленной ценности."""
        def f():
            b = self.b
            if name == "none":
                return ~self.no
            kind, _, v = name.partition(":")
            with np.errstate(invalid="ignore"):
                if kind == "fs>":
                    return self.atr(5) / self.atr(50) > float(v)
                if kind == "fs<":
                    return self.atr(5) / self.atr(50) < float(v)
                if kind == "pct>":
                    return self.pct(14, 250) > float(v)
                if kind == "pct<":
                    return self.pct(14, 250) < float(v)
                if kind in ("er>", "er<"):
                    e = np.abs(lib.er(b.c, 20)); return e > float(v) if kind == "er>" else e < float(v)
                if kind in ("adx>", "adx<"):
                    e = lib.adx(b.h, b.l, b.c, 14)[0]; return e > float(v) if kind == "adx>" else e < float(v)
                if kind in ("hurst>", "hurst<"):
                    e = self.get("hurst", lambda: lib.features(b).hurst.to_numpy()); return e > float(v) if kind == "hurst>" else e < float(v)
                if kind == "effatr>":
                    return np.abs(b.c - lib.lag(b.c, 20)) / (lib.r_mean_std(self.tr, 20)[0] * 20) > float(v)
            raise ValueError(name)
        return self.get(("f", name), f)

    def vwap(self):
        b = self.b
        return self.get("vwap", lambda: lib.day_vwap(np.asarray(b.t.normalize().asi8 // 86_400_000_000_000), b.h, b.l, b.c, b.v))


def cross(up):
    """+1 в момент, когда условие стало истинным."""
    p = np.r_[False, up[:-1]]
    return up & ~p


ATRF = ("none", "fs>:1.0", "fs>:1.2", "fs<:1.0", "fs<:0.8", "pct>:50", "pct>:80", "pct<:50", "pct<:20")
RIVAL = ("er>:0.25", "adx>:25", "hurst>:0.5", "effatr>:0.25")
MRF = ("none", "fs<:1.0", "fs<:0.8", "fs>:1.2", "pct<:50", "pct<:20", "pct>:80", "er<:0.25", "adx<:20", "hurst<:0.5")
GRID = {
    "trend": dict(fast=(10, 20, 40), slow=(50, 100, 200), filt=ATRF + RIVAL + ("vwap",), atrp=(14, 50), trail=(3, 5, 8)),
    "volbreak": dict(atrp=(5, 14, 50), k=(.5, .75, 1, 1.5, 2, 3), trail=(2, 4, 6), tmax=(20, 100), filt=("none", "pct<:50", "pct>:50")),
    "squeeze": dict(don=(20, 50, 100), norm=(100, 250, 500), pct=(5, 10, 20, 35, 100), trail=(2, 4, 6), hold=(5, 20)),
    "meanrev": dict(sma=(20, 50, 100), k=(1.5, 2, 2.5, 3, 4, 5), stop=(2, 4), filt=MRF),
    "exhaust": dict(n=(10, 20, 50), k=(3, 5, 7, 10), pct=(0, 80, 95), stop=(2, 4), tp=(1.5, 3, 6)),
    "falsebrk": dict(don=(20, 50, 100), back=(1, 3, 6), stop=(1.5, 3), tp=(1.5, 3, 6), filt=("none", "fs<:1.0", "fs>:1.2", "pct<:35", "pct>:65")),
    "switch": dict(gate=("fs", "pct", "effatr", "er"), thr=(.3, .5, .7), don=(20, 50), k=(2, 3), sma=(20, 50), trail=(3, 6)),
    "exits": dict(don=(20, 50, 100), mode=("atr", "fixed"), sl=(1, 2, 3, 5), tp=(2, 4, 8, INF), trail=(0, 3, 6)),
    "sizing": dict(don=(20, 50, 100), size=("const", "atr14", "atr50", "rv20", "atr14cap"), trail=(3, 5, 8), look=(100, 500)),
}


def build(cx, cls, p):
    """→ аргументы ядра: sig, exl, exs, a, sl, tp, tr, tmax, w."""
    b = cx.b; c = b.c; no = cx.no; a = cx.atr(p.get("atrp", 14)); w = cx.one; big = 10 ** 9
    S = lambda L, Q: np.where(np.asarray(L), 1, np.where(np.asarray(Q), -1, 0)).astype(np.int8)
    with np.errstate(invalid="ignore", divide="ignore"):
        if cls == "trend":
            f, s = cx.ema(p["fast"]), cx.ema(p["slow"]); L, Q = f > s, f < s
            if p["filt"] == "vwap":
                gl, gq = c > cx.vwap(), c < cx.vwap()
            else:
                gl = gq = cx.filt(p["filt"])
            return S(cross(L) & gl, cross(Q) & gq), Q, L, a, INF, INF, p["trail"], big, w
        if cls == "volbreak":
            d = c - lib.lag(c, 1); a1 = lib.lag(a, 1); g = cx.filt(p["filt"])
            return S((d > p["k"] * a1) & g, (d < -p["k"] * a1) & g), no, no, a, INF, INF, p["trail"], p["tmax"], w
        if cls in ("squeeze", "exits", "sizing", "falsebrk"):
            hi, lo = cx.don(p["don"]); L, Q = cross(c > hi), cross(c < lo)
        if cls == "squeeze":
            q = cx.pct(14, p["norm"]) <= p["pct"]; j = pd.Series(q).rolling(p["hold"], min_periods=1).max().to_numpy() > 0
            return S(L & j, Q & j), no, no, a, INF, INF, p["trail"], big, w
        if cls == "meanrev":
            m = cx.sma(p["sma"]); z = (c - m) / a; g = cx.filt(p["filt"])
            return S(cross(z < -p["k"]) & g, cross(z > p["k"]) & g), c >= m, c <= m, a, p["stop"], INF, INF, 5 * p["sma"], w
        if cls == "exhaust":
            z = (c - lib.lag(c, p["n"])) / a; g = cx.pct(14, 250) >= p["pct"]
            return S(cross((z < -p["k"]) & g), cross((z > p["k"]) & g)), no, no, a, p["stop"], p["tp"], INF, 2 * p["n"], w
        if cls == "falsebrk":
            g = cx.filt(p["filt"]); k = p["back"]
            r = lambda u: pd.Series(np.r_[False, u[:-1]]).rolling(k, min_periods=1).max().to_numpy() > 0
            return S(r(Q) & (c > lo) & g & (cross(r(Q) & (c > lo))), r(L) & (c < hi) & g & cross(r(L) & (c < hi))), no, no, a, p["stop"], p["tp"], INF, 100, w
        if cls == "switch":
            k = p["gate"]
            v = cx.pct(14, 250) / 100 if k == "pct" else cx.get(("sw", k), lambda: lib.r_pct(
                cx.atr(5) / cx.atr(50) if k == "fs" else np.abs(lib.er(c, 20)) if k == "er" else
                np.abs(c - lib.lag(c, 20)) / (lib.r_mean_std(cx.tr, 20)[0] * 20), 250)) / 100
            T = v > p["thr"]; hi, lo = cx.don(p["don"]); m = cx.sma(p["sma"]); z = (c - m) / a
            L = np.where(T, cross(c > hi), cross(z < -p["k"])); Q = np.where(T, cross(c < lo), cross(z > p["k"]))
            return S(L, Q), ~T & (c >= m) & np.r_[False, (c < m)[:-1]], ~T & (c <= m) & np.r_[False, (c > m)[:-1]], a, INF, INF, p["trail"], big, w
        if cls == "exits":
            u = a
            if p["mode"] == "fixed":       # та же средняя дистанция, но без подстройки к волатильности: медиана ATR/C на IS
                is_ = b.t < lib.OOS if (b.t < lib.OOS).sum() > 500 else np.ones(b.n, bool)
                u = np.where(np.isfinite(a), np.nanmedian((a / c)[is_]) * c, np.nan)
            return S(L, Q), no, no, u, p["sl"], p["tp"], p["trail"] or INF, big, w
        if cls == "sizing":
            v = {"const": None, "atr14": cx.atr(14) / c, "atr50": cx.atr(50) / c, "atr14cap": cx.atr(14) / c,
                 "rv20": lib.r_mean_std(np.diff(cx.x, prepend=cx.x[0]), 20)[1]}[p["size"]]
            if v is not None:
                ref = cx.get(("ref", p["size"], p["look"]), lambda: lib.r_mean_std(v, p["look"])[0])
                w = np.clip(np.nan_to_num(ref / v, nan=1.0), .25, 1.0 if p["size"] == "atr14cap" else 4.0)
            return S(L, Q), no, no, a, INF, INF, p["trail"], big, w
    raise ValueError(cls)


def run(cx, cls, p, shift=0):
    sig, xl, xs, a, sl, tp, tr, tm, w = build(cx, cls, p); b = cx.b
    a = np.nan_to_num(a, nan=0.0)
    return simulate(b.o, b.h, b.l, b.c, b.roll, cx.tb, cx.mon, len(cx.months), sig, np.asarray(xl, bool), np.asarray(xs, bool),
                    a, float(sl), float(tp), float(tr), int(tm), np.asarray(w, float), True)


def grid(cls):
    k = list(GRID[cls]); out = [dict(zip(k, v)) for v in itertools.product(*GRID[cls].values())]
    if cls == "exits":
        out = [p for p in out if not (p["tp"] < INF and p["trail"])]
    if cls == "sizing":
        out = [p for p in out if not (p["size"] == "const" and p["look"] != 100)]
    return out


def job(arg):
    t, tf = arg; t0 = time.time(); cx = Ctx(lib.load(t, tf)); M = {}; meta = []
    for cls in GRID:
        g = grid(cls); A = np.empty((len(g), 2, 4, len(cx.months)), np.float32)
        for i, p in enumerate(g):
            A[i] = run(cx, cls, p)[0]
        M[cls] = A
    np.savez(lib.WORK / f"st_{t}_{tf}.npz", months=cx.months.astype(str).to_numpy(str), **M)
    return t, tf, sum(len(v) for v in M.values()), round(time.time() - t0, 1)


if __name__ == "__main__":
    jobs = [(t, tf) for tf in sys.argv[1].split(",") for t in lib.INST]
    print({k: len(grid(k)) for k in GRID}, sum(len(grid(k)) for k in GRID))
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as ex:
        for r in ex.map(job, jobs):
            print(r, flush=True)
