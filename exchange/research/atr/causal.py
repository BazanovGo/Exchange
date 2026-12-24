"""Причинная перепроверка направленных IC.

Ранговый IC внутри месяца центрирует признак по среднему этого же месяца, а оно в момент решения неизвестно. Для
признаков уровня (ln ATR/C, rv) это может создать мнимую связь с направлением. Здесь признак переведён в перцентиль по
распределению IS (границы заморожены), цель — ход в ATR·√h; эффект — наклон цели по перцентилю (0 → 1), ошибка — Ньюи–Уэст по
блокам времени, нуль — тот же наклон на зеркальном рынке. Никакой нормировки внутри блока нет."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats as sps

import lib

NCAL = {"M1": 1, "M10": 3, "H1": 12, "D1": 60}
H = np.array(lib.HORIZONS); TG = [("dir", h) for h in H] + [("cont", h) for h in H] + [("er", h) for h in H if h >= 10]
NAMES = list(lib.ATR_FEATURES) + list(lib.BASE_FEATURES)


def one(arg):
    """→ {период: (блоки, вклад[блок, признак, цель])}: вклад блока в наклон, среднее по блокам ≈ наклон."""
    t, tf, r = arg; b = lib.load(t, tf)
    if r is not None:
        b = lib.mirror(b, np.random.default_rng(80_000 + r))
    F = lib.features(b); per = b.period; fw = lib.forward(b.h, b.l, b.c, H); a = np.exp(F.natr.to_numpy(float)); x = np.log(b.c); s = np.sign(x - lib.lag(x, 20))
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.clip(fw[0] / (a * np.sqrt(H)[:, None]), -8, 8)
    Y = np.concatenate([z, z * s, fw[2][H >= 10]]).astype(np.float32)
    if tf == "D1":
        Y[[i for i, (_, h) in enumerate(TG) if h == 100]] = np.nan
    blk = np.asarray(b.t.year * 12 + b.t.month - 1); blk = blk // 3 if tf == "D1" else blk; out = {}
    is_ = per == 0 if t in lib.CORE else per >= 0
    G = {}
    for f in NAMES:
        v = F[f].to_numpy(float); e = np.nanquantile(v[is_], np.arange(1, 100) / 100); g = (np.searchsorted(e, v, side="right") + .5) / 100; g[~np.isfinite(v)] = np.nan; G[f] = g
    for p in ((0,) if r is not None else (0, 1, 2)):
        m = np.flatnonzero(per == p)
        if len(m) < 100:
            continue
        cut = np.r_[0, np.flatnonzero(np.diff(blk[m])) + 1]; ids = blk[m][cut]; C = np.full((len(ids), len(NAMES), len(TG)), np.nan, np.float32); y = Y[:, m]
        ok = np.isfinite(y).all(0) if tf != "D1" else np.isfinite(y[0]); y = np.where(ok, y, np.nan); y = np.nan_to_num(y - np.nanmean(y, 1, keepdims=True))
        for i, f in enumerate(NAMES):
            g = G[f][m]; w = ok & np.isfinite(g); q = np.where(w, g - g[w].mean(), 0).astype(np.float32); n = len(ids)
            C[:, i] = (np.add.reduceat(q * y, cut, axis=1) / (np.mean(q[w] ** 2) * w.sum()) * n).T
        out[p] = (ids, C)
    return out


def combine(res, p):
    """Среднее по инструментам внутри блока; возвращает ряд блоков и наклон по инструментам."""
    res = [x[p] for x in res if p in x]; ids = sorted({i for u, _ in res for i in u}); K = np.full((len(ids), len(res)) + res[0][1].shape[1:], np.nan, np.float32)
    for j, (u, c) in enumerate(res):
        K[[ids.index(i) for i in u], j] = c
    return np.nanmean(K, 1).reshape(len(ids), -1), np.nanmean(K, 0)


def main(tfs, nproc):
    np.seterr(all="ignore"); import warnings; warnings.simplefilter("ignore")
    for tf in tfs:
        jobs = [(t, tf, None) for t in lib.INST] + [(t, tf, r) for r in range(NCAL[tf]) for t in lib.CORE]
        with ProcessPoolExecutor(nproc) as ex:
            R = list(ex.map(one, jobs))
        real, mir = R[:8], R[8:]; nu = np.stack([combine(mir[i * 6:i * 6 + 6], 0)[0] for i in range(NCAL[tf])]); T0 = nu.shape[1]
        nm = nu.mean((0, 1)); ns = lib.nw_t(nu.mean(0), 2)[1]; k = len(NAMES) * len(TG)
        d = pd.DataFrame({"tf": tf, "feature": np.repeat(NAMES, len(TG)), "target": [t for _ in NAMES for t, _ in TG], "h": [int(h) for _ in NAMES for _, h in TG], "b_null": nm})
        for p, w in enumerate(("is", "oos", "ctrl")):
            x, by = combine(real[:6] if p == 0 else real, p); m, se, _ = lib.nw_t(x, 2); m = m - nm; se = np.hypot(se, ns); d[f"b_{w}"], d[f"t_{w}"], d[f"blocks_{w}"] = m, m / se, len(x)
            if p == 0:
                d["same_sign_is"] = (np.sign(by.reshape(6, k) - nm) == np.sign(m)).sum(0)
        x = np.concatenate([combine(real, p)[0] for p in (1, 2)]); m, se, _ = lib.nw_t(x, 2); d["b_post"], d["t_post"] = m - nm, (m - nm) / np.hypot(se, ns); d["blocks_post"] = len(x)
        d.to_parquet(lib.WORK / f"causal_{tf}.parquet"); print(tf, T0, flush=True)


def collect():
    d = pd.concat(pd.read_parquet(lib.WORK / f"causal_{tf}.parquet") for tf in ("M1", "M10", "H1", "D1")); d = d[~((d.tf == "D1") & (d.h == 100))].reset_index(drop=True)
    d["group"] = np.where(d.feature.isin(lib.ATR_FEATURES), "ATR", "база"); d["p_is"] = 2 * sps.t.sf(d.t_is.abs(), d.blocks_is - 1); d["q_is"] = lib.fdr_by(d.p_is.to_numpy())
    for w in ("oos", "ctrl", "post"):
        d[f"p1_{w}"] = sps.t.sf(d[f"t_{w}"] * np.sign(d.b_is), d[f"blocks_{w}"] - 1)
    d["confirmed"] = (d.q_is < .05) & (d.same_sign_is >= 5) & np.where(d.tf == "D1", d.p1_post < .025, (d.p1_oos < .05) & (d.p1_ctrl < .05))
    d.to_csv(lib.RES / "causal_tests.csv", index=False, float_format="%.6g"); print(d.groupby(["tf", "target", "group"]).agg(n=("confirmed", "size"), is_=("q_is", lambda s: (s < .05).sum()), ok=("confirmed", "sum")).to_string())
    c = d[d.confirmed]; c = c.assign(a=c.b_is.abs()).sort_values("a", ascending=False).groupby(["tf", "target", "group"]).head(4).sort_values(["tf", "target"]); print(c[["tf", "feature", "target", "h", "b_is", "b_oos", "b_ctrl", "t_is", "b_null", "same_sign_is"]].round(3).to_string())


if __name__ == "__main__":
    collect() if "collect" in sys.argv else main(sys.argv[1].split(","), int(os.environ.get("NPROC", 3)))
