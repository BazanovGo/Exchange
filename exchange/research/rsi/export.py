"""Выгрузка тяжёлых промежуточных таблиц WORK в компактные файлы results/: пары периодов, выходы, инструменты, пересечения."""
import causal  # noqa: F401  (порядок импорта: каталог rsi раньше atr)
import numpy as np
import pandas as pd

import maps
import surf
from osc import RES, WORK, lib


def sr(x):
    s = x.std(-1, ddof=1); return np.where(s > 1e-9, 2 * x.mean(-1) / np.maximum(s, 1e-9), 0)


def pairs():
    P = np.arange(2, 251); Z = {}; rows = []
    for f in sorted(WORK.glob("pairs_*.npz")):
        nm = f.stem[6:]; z = np.load(f); g, c = z["g"], z["c"]; kind, tf, *m = nm.split("_"); off = ~np.eye(249, dtype=bool) if kind in ("two", "asym") else np.ones((249, 249), bool)
        for d, s in (("следование", 1), ("против", -1)):
            a, b, gr = sr(s * g[..., :40] - c[..., :40]), sr(s * g[..., 40:] - c[..., 40:]), sr(s * g[..., :40]); i, j = np.unravel_index(np.where(off, a, -9).argmax(), a.shape); y = slice(max(0, i - 3), i + 4), slice(max(0, j - 3), j + 4)
            rows.append(dict(kind=kind, tf=tf, mirror=m[0][1:] if m else "", dir=d, best_i=P[i], best_j=P[j], sr_is=a[i, j], sr_post=b[i, j], nb_is=a[y].mean(), nb_post=b[y].mean(), pos_is=(a[off] > 0).mean(), pos_post=(b[off] > 0).mean(), gross_pos=(gr[off] > 0).mean(), corr=np.corrcoef(a[off], b[off])[0, 1]))
            if not m and d == "следование":
                q = lambda v: np.clip(np.round(v * 25), -127, 127).astype(np.int8); Z[f"{kind}_{tf}_is"], Z[f"{kind}_{tf}_post"] = q(a), q(b)
    np.savez_compressed(RES / "pairs.npz", **Z); d = pd.DataFrame(rows); d.to_csv(RES / "pairs.csv", index=False, float_format="%.4g"); print(d.round(2).to_string())


def ex():
    d = pd.concat(pd.read_parquet(f) for f in sorted(WORK.glob("exits_*.parquet"))).drop_duplicates(["tf", "entry", "group", "p1", "p2", "p3"]); d.astype({k: "float32" for k in d.columns if k.startswith(("sr_", "gross", "trades"))}).to_parquet(RES / "exits.parquet"); k = []
    for (tf, e, g), z in d[d.trades_yr > 3].groupby(["tf", "entry", "group"], sort=False):
        b = z.loc[z.sr_is.idxmax()]; k.append(dict(tf=tf, entry=e, group=g, n=len(z), pos_is=(z.sr_is > 0).mean(), pos_post=(z.sr_post > 0).mean(), med_is=z.sr_is.median(), med_post=z.sr_post.median(), best=f"{b.p1:g}/{b.p2:g}/{b.p3:g}", best_is=b.sr_is, best_post=b.sr_post, corr=z.sr_is.corr(z.sr_post)))
    k = pd.DataFrame(k); k.to_csv(RES / "exits_summary.csv", index=False, float_format="%.4g"); print(k.round(2).to_string())


def instruments():
    """Доля прибыльных точек по инструментам и согласованность знака (правило 5 из 6)."""
    rows = []
    for tf in ("M5", "M15", "H1", "H4"):
        f = WORK / f"inst_{tf}_rma.npy"
        if not (d := WORK / f"surf_{tf}_rma.done.npy").exists() or not np.load(d).all():
            continue
        A = np.load(f, mmap_mode="r"); k6 = [lib.INST.index(t) for t in lib.CORE]
        for j, k in enumerate(surf.KEEP):
            x = np.asarray(A[:, j], np.float32); act = np.abs(x[k6][:, :, 0]).sum(0) > 0; p, q = (x[k6][:, :, 2] > 0).sum(0), (x[k6][:, :, 3] > 0).sum(0); r = dict(tf=tf, mech=k, all6_is=(p[act] == 6).mean(), five_is=(p[act] >= 5).mean(), five_both=((p[act] >= 5) & (q[act] >= 5)).mean(), gross6_is=((x[k6][:, :, 0] > 0).sum(0)[act] == 6).mean())
            for t in lib.INST:
                y = x[lib.INST.index(t)]; r[f"{t}_is"], r[f"{t}_post"] = float((y[:, 2][act] > 0).mean()), float((y[:, 3][act] > 0).mean())
            rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(RES / "instruments.csv", index=False, float_format="%.4g"); print(d.round(2).to_string())


def crossmaps():
    Z = {}
    for tf in ("M1", "M10", "H1", "D1"):
        A = np.load(WORK / f"cross_{tf}.npy"); Z[f"{tf}_t"] = np.clip(np.round(np.nan_to_num(A[..., 1]) * 10), -127, 127).astype(np.int8); Z[f"{tf}_m"] = np.clip(np.round(np.nan_to_num(A[..., [0, 2, 4]]) * 250), -127, 127).astype(np.int8); Z[f"{tf}_n"] = np.array(maps.XP[tf])
    np.savez_compressed(RES / "cross_maps.npz", **Z)


if __name__ == "__main__":
    import sys
    np.seterr(all="ignore")
    for k in sys.argv[1].split(","):
        dict(pairs=pairs, exits=ex, instruments=instruments, cross=crossmaps)[k]()
