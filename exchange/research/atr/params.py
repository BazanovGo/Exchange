"""Карты параметров: период ATR 2–250, нормировка 10–500, сглаживание, быстрый × медленный, пороги 5–95%,
множитель ATR 0.25–10. Этап 1 — грубая сетка, этап 2 — сгущение вокруг лучшего плато IS, этап 3 — соседи и OOS/CTRL."""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import lib
import strat
import strat_analyze as sa
from stats import ic_blocks

warnings.simplefilter("ignore")
P = (2, 3, 5, 7, 10, 14, 20, 30, 50, 75, 100, 150, 200, 250)
W = (10, 20, 50, 100, 250, 500)
FA, SL = (2, 3, 5, 7, 10, 14, 20, 30, 40, 50), (10, 20, 30, 50, 75, 100, 150, 200, 250)
KIND = ("Wilder", "SMA", "EMA", "WMA")
KS = (.25, .5, .75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10)


def ics(b, keys, X, per):
    x = np.log(b.c); fw = lib.forward(b.h, b.l, b.c, np.array([5, 20])); s = np.sign(x - lib.lag(x, 20))
    Y = np.stack([np.stack([np.log(np.maximum(fw[1, 1], 1e-7)), fw[0, 1] * s, fw[2, 1]])]).astype(np.float32).reshape(1, 3, -1)
    blk = np.asarray(b.t.year * 12 + b.t.month); blk = blk // 3 if b.tf == "D1" else blk
    ic, lab, bid = ic_blocks(X, Y, blk, per); return [(k, p, y, ic[lab == p, i, j].mean(), int((lab == p).sum())) for i, k in enumerate(keys) for p in (0, 1, 2) if (lab == p).any() for j, y in enumerate(("rv", "cont", "er"))]


def feats(b, spec):
    tr = lib.true_range(b.h, b.l, b.c); A = {}
    g = lambda p, k: A.setdefault((p, k), np.log(np.maximum(lib.smooth(tr, p, k) / b.c, 1e-9))); X = np.empty((b.n, len(spec)), np.float32)
    for j, (typ, a, c, k) in enumerate(spec):
        X[:, j] = g(a, k) - lib.r_mean_std(g(a, k), c)[0] if typ == "norm" else g(a, k) - g(c, k)
    return X


def job(arg):
    t, tf, spec = arg; b = lib.load(t, tf); per = b.period.copy(); per[:800] = -1
    return [(t, tf, *k, p, y, v, n) for k, p, y, v, n in ics(b, spec, feats(b, spec), per)]


def coarse():
    s = [("norm", p, w, k) for p in P for w in W for k in range(4)] + [("fs", f, q, k) for f in FA for q in SL if q > f for k in range(4)]; return s


def main(tf):
    cols = "inst tf typ a b kind period target ic n".split(); ex = ProcessPoolExecutor(2)
    d = pd.DataFrame([r for q in ex.map(job, [(t, tf, coarse()) for t in lib.INST]) for r in q], columns=cols); d["stage"] = 1; fine = []
    for typ in ("norm", "fs"):                    # уточнение по IS-цели rv и cont вокруг лучшей средней по инструментам точки
        for y in ("rv", "cont"):
            m = d[(d.typ == typ) & (d.period == 0) & (d.target == y) & (d.kind == 0) & d.inst.isin(lib.CORE)].groupby(["a", "b"]).ic.mean()
            a, c = m.abs().idxmax()
            for u in (.7, .85, 1, 1.15, 1.35):
                for v in (.7, .85, 1, 1.15, 1.35):
                    q = (typ, max(2, round(a * u)), max(4, round(c * v)), 0)
                    if q not in fine and (typ == "norm" or q[2] > q[1]):
                        fine.append(q)
    f = pd.DataFrame([r for q in ex.map(job, [(t, tf, fine) for t in lib.INST]) for r in q], columns=cols); f["stage"] = 2
    pd.concat([d, f]).to_parquet(lib.WORK / f"par_{tf}.parquet"); print(tf, len(d), len(f), flush=True)


def thresholds(tf):
    out = []
    for t in lib.INST:
        b = lib.load(t, tf); F = lib.features(b); per = b.period; fw = lib.forward(b.h, b.l, b.c, np.array([20])); x = np.log(b.c); s = np.sign(x - lib.lag(x, 20)); v = F.atr_pct250.to_numpy(float)
        rel = fw[1, 0] / np.exp(F.rv100.to_numpy(float)); z = fw[0, 0] * s / np.exp(F.rv100.to_numpy(float)) / np.sqrt(20)
        for q in range(5, 100, 5):
            for p in (0, 1, 2):
                ok = (per == p) & np.isfinite(v) & np.isfinite(z); a = ok & (v > q); c = ok & (v <= q)
                if a.sum() > 50 and c.sum() > 50:
                    out.append((t, tf, q, p, rel[a].mean() - rel[c].mean(), z[a].mean() - z[c].mean(), fw[2, 0][a].mean() - fw[2, 0][c].mean(), int(a.sum()), int(c.sum())))
    return pd.DataFrame(out, columns="inst tf q period d_rv d_cont d_er n_above n_below".split())


def surf_job(arg):
    t, tf = arg; cx = strat.Ctx(lib.load(t, tf)); pts = [("don×k", n, k, 14) for n in (10, 20, 30, 50, 75, 100, 150, 200) for k in KS] + [("atr×k", 50, k, p) for p in (2, 5, 10, 14, 20, 50, 100, 250) for k in KS]
    mode = {"mode": "atr", "sl": strat.INF, "tp": strat.INF}
    A = np.stack([strat.run(cx, "exits", {"don": n, "atrp": p, "trail": k, **mode})[0] for _, n, k, p in pts]); return pts, sa.align(A, cx.months.astype(str))


def surfaces(tf):
    with ProcessPoolExecutor(2) as ex:
        r = list(ex.map(surf_job, [(t, tf) for t in lib.INST]))
    sg = {t: sa.sigma(t) for t in lib.INST}; pts = r[0][0]; out = []
    X = np.nanmean(np.stack([sa.net(r[i][1]) / sg[t] * .03 for i, t in enumerate(lib.CORE)]), 0)
    for i, p in enumerate(pts):
        for si, sd in enumerate(sa.SIDES):
            out.append((tf, *p, sd, float(sa.sharpe(X[i, si, sa.WIN["is"]])), float(sa.sharpe(X[i, si, sa.O0:]))))
    return pd.DataFrame(out, columns="tf surface don k atrp side sr_is sr_post".split())


if __name__ == "__main__":
    for tf in [q for q in sys.argv[1].split(",") if q != "-"]:
        main(tf)
    if len(sys.argv) > 2:
        # сначала пулы процессов: после параллельного numba в родителе fork небезопасен
        pd.concat([surfaces(q) for q in ("H4", "H1", "M15")]).to_csv(lib.RES / "strategy_surfaces.csv", index=False)
        pd.concat([thresholds(q) for q in ("M10", "H1", "D1")]).to_csv(lib.RES / "thresholds.csv", index=False)
        d = pd.concat(pd.read_parquet(lib.WORK / f"par_{q}.parquet") for q in ("D1", "H1", "M10")); d["ic"] = d.ic.astype("float32"); d.to_parquet(lib.RES / "param_ic.parquet")
