"""Захват трендов. История каждого инструмента делится зигзагом на движения (разворот не меньше θ); движения размечены
задним числом и служат только мерой: сколько каждая система забрала и сколько отдала. То же — на зеркальных рынках.

Доля захвата = Σ(позиция · доходность) / размер движения. θ = 1 месячная волатильность инструмента."""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

from ma_core import CANON, RES, SG, don, hold_sign, lib, ma, month
from ma_filters import hyst


@njit(cache=True)
def zigzag(x, th):
    """Индексы экстремумов зигзага по закрытиям."""
    n = len(x); piv = [0]; hi = lo = 0; d = 0
    for t in range(1, n):
        if x[t] > x[hi]: hi = t
        if x[t] < x[lo]: lo = t
        if d >= 0 and x[hi] - x[t] >= th:
            if d or hi: piv.append(hi)
            d = -1; lo = t; hi = t
        elif d <= 0 and x[t] - x[lo] >= th:
            if d or lo: piv.append(lo)
            d = 1; hi = t; lo = t
    return np.array(piv + [n - 1])


def systems(b):
    a = lib.atr(b, 14); out = {}
    for f, s in CANON:
        F, S = ma(b, f, "EMA"), ma(b, s, "EMA"); out["ema", s, f] = hold_sign(F - S); out["band", s, f] = hyst((F - S) / (a * (s / 14) ** .5), .5, False)
    for n in (20, 40, 80, 160, 320):
        out["don", n, 0] = don(b, n)
    return out


def legs(b, th):
    x = np.log(b.c); z = np.unique(zigzag(x, th)); r = np.r_[0, np.diff(np.log(b.o)), 0][1:]; L = []            # r[t] — от открытия t до t+1
    sz = np.diff(x[z]); post = month(b)[z[1:]] >= 120
    for (k, s, f), y in systems(b).items():
        p = np.r_[0, y[:-1]]; g = np.r_[0, np.cumsum(p * r)]; cap = g[z[1:] + 1] - g[z[:-1] + 1]; d = np.sign(sz); lag = np.ones(len(sz))
        for i in range(len(sz)):
            h = np.flatnonzero(p[z[i] + 1:z[i + 1] + 1] == d[i])
            if len(h):
                lag[i] = min(max(abs(np.log(b.o[z[i] + 1 + h[0]]) - x[z[i]]) / abs(sz[i]), 0), 1)
        L.append(pd.DataFrame(dict(sys=k, S=s, F=f, size=np.abs(sz) / th, dir=d, bars=np.diff(z), cap=cap / th, lag=lag, post=post)))
    return pd.concat(L)


def job(a):
    warnings.simplefilter("ignore"); np.seterr(all="ignore"); t, tf, seed = a; b = lib.load(t, tf); b = b if seed < 0 else lib.mirror(b, np.random.default_rng(9000 + seed)); return legs(b, SG[t]).assign(inst=t, tf=tf, seed=seed)


BINS = (1, 1.5, 2, 3, 4, 6, 99)


def main():
    J = [(t, tf, s) for tf, k in (("H1", 20), ("H4", 40), ("D1", 40)) for s in range(-1, k) for t in lib.CORE]
    with ProcessPoolExecutor(3) as ex:
        d = pd.concat(ex.map(job, J, chunksize=6))
    d["bin"] = pd.cut(d["size"], BINS, right=False, labels=False); d["kind"] = np.where(d.seed < 0, "рынок", "зеркало")
    one = d[(d.sys == "ema") & (d.S == 40) & (d.F == 1)]
    k = one.groupby(["tf", "kind", "seed", "bin"])["size"].agg(["size", "sum"]).reset_index(); k.to_csv(RES / "legs_count.csv", index=False, float_format="%.5g")
    g = d.groupby(["tf", "kind", "sys", "S", "seed", "bin"]).agg(cap=("cap", "sum"), size=("size", "sum"), lag=("lag", "mean"), n=("cap", "size")).reset_index()
    g.to_csv(RES / "legs_capture.csv.gz", index=False, float_format="%.5g")
    r = d[d.seed < 0]; c = r.groupby(["tf", "sys", "S", "F", "post"]).apply(lambda q: pd.Series(dict(capture=q.cap.sum() / q["size"].sum(), big=q.cap[q["size"] >= 3].sum() / q["size"].sum(), small=q.cap[q["size"] < 3].sum() / q["size"].sum(), lag_big=q.lag[q["size"] >= 3].mean(), n=len(q)))).reset_index()
    c.to_csv(RES / "capture.csv", index=False, float_format="%.4g")
    one[one.seed < 0][["inst", "tf", "size", "dir", "bars", "post"]].to_csv(RES / "legs.csv", index=False, float_format="%.4g")


if __name__ == "__main__":
    main()
