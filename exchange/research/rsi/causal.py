"""Причинная проверка признаков: наклон будущего исхода по перцентилю признака (границы — IS), минус зеркальный рынок.

Вход считается по следующему открытию: отскок между ценой покупки и продажи на последнем закрытии в результат не попадает.
dir — ход от O[t+1] до O[t+1+h] в ATR·√h; cont — он же по знаку последних 14 баров; er — |ER| на h; rv — ln(будущая σ / σ100)."""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from numba import njit
from scipy import stats as sps

import feats
from osc import RES, WORK, lib

H = np.array([1, 2, 3, 5, 10, 20, 50, 100, 250]); TG = [(k, h) for k in ("dir", "cont", "er", "rv") for h in H if k in ("dir", "cont") or h >= 10]
NCAL = {"M1": 1, "M10": 3, "H1": 10, "D1": 40}; NM = list(feats.NAME)


@njit(cache=True)
def outcome(lo, hor):
    """Ход, реализованная σ и |ER| между открытиями."""
    n = len(lo); out = np.full((3, len(hor), n), np.nan, np.float32); mh = hor[-1]
    for i in range(n - 2):
        q = 0.0; s = 0.0; k = 0
        for j in range(1, mh + 1):
            if i + 1 + j >= n:
                break
            r = lo[i + 1 + j] - lo[i + j]; q += r * r; s += abs(r)
            if j == hor[k]:
                e = lo[i + 1 + j] - lo[i + 1]; out[0, k, i] = e; out[1, k, i] = np.sqrt(q / j); out[2, k, i] = abs(e) / s if s > 0 else 0.0; k += 1
    return out


def period(b):
    p = np.zeros(b.n, np.int8); a, c = np.searchsorted(b.t.values, [lib.OOS.to_datetime64(), lib.CTRL.to_datetime64()]); p[a:], p[c:] = 1, 2
    for e in (a, c, b.n):
        p[max(0, e - (50 if b.tf == "D1" else 251)):e] = -1
    return p


def bars(t, tf, r=None):
    b = lib.load(t, tf)
    if r is not None:
        b = lib.mirror(b, np.random.default_rng(80_000 + r)); b.mir = True
    return b


def one(arg):
    t, tf, r = arg; warnings.simplefilter("ignore"); np.seterr(all="ignore"); b = bars(t, tf, r); F, a = feats.features(b); per = period(b); fw = outcome(np.log(b.o), H); x = np.log(b.c)
    s = np.sign(x - lib.lag(x, 14)); z = np.clip(fw[0] / (a / b.c * np.sqrt(H)[:, None]), -8, 8); s100 = lib.r_mean_std(np.diff(x, prepend=x[0]), 100)[1]
    Y = np.concatenate([z, z * s, fw[2][H >= 10], np.log((fw[1][H >= 10] + 1e-9) / (s100 + 1e-9))]).astype(np.float32); names = [f for f in NM if f in F]
    if tf == "D1":
        Y[[i for i, (_, h) in enumerate(TG) if h > 50]] = np.nan
    blk = np.asarray(b.t.year * 12 + b.t.month - 1); blk = blk // 3 if tf == "D1" else blk; out = {}; is_ = per == 0 if t in lib.CORE else per >= 0
    for p in ((0,) if r is not None else (0, 1, 2)):
        m = np.flatnonzero(per == p)
        if len(m) < 100:
            continue
        cut = np.r_[0, np.flatnonzero(np.diff(blk[m])) + 1]; ids = blk[m][cut]; C = np.full((len(ids), len(NM), len(TG)), np.nan, np.float32); y = Y[:, m]
        ok = np.isfinite(y[0] if tf == "D1" else y).all(0) if tf != "D1" else np.isfinite(y[0]); y = np.where(ok, y, np.nan); y = np.nan_to_num(y - np.nanmean(y, 1, keepdims=True))
        for f in names:
            v = F[f]; e = np.nanquantile(v[is_], np.arange(1, 100) / 100); g = ((np.searchsorted(e, v[m], side="right") + np.searchsorted(e, v[m], side="left")) / 2 + .5) / 100
            w = ok & np.isfinite(v[m]); q = np.where(w, g - g[w].mean(), 0).astype(np.float32); C[:, NM.index(f)] = (np.add.reduceat(q * y, cut, axis=1) / (np.mean(q[w] ** 2) * w.sum()) * len(ids)).T
        out[p] = (ids, C)
    return out


def combine(res, p):
    res = [x[p] for x in res if p in x]; ids = sorted({i for u, _ in res for i in u}); K = np.full((len(ids), len(res)) + res[0][1].shape[1:], np.nan, np.float32)
    for j, (u, c) in enumerate(res):
        K[[ids.index(i) for i in u], j] = c
    return np.nanmean(K, 1).reshape(len(ids), -1), np.nanmean(K, 0)


def main(tfs, nproc):
    warnings.simplefilter("ignore")
    for tf in tfs:
        jobs = [(t, tf, None) for t in lib.INST] + [(t, tf, r) for r in range(NCAL[tf]) for t in lib.CORE]
        with ProcessPoolExecutor(nproc) as ex:
            Q = list(ex.map(one, jobs))
        real, mir = Q[:8], Q[8:]; nu = np.stack([combine(mir[i * 6:i * 6 + 6], 0)[0] for i in range(NCAL[tf])]); nm = np.nanmean(nu, (0, 1)); ns = lib.nw_t(np.nanmean(nu, 0), 2)[1]; k = len(NM) * len(TG)
        d = pd.DataFrame({"tf": tf, "feature": np.repeat(NM, len(TG)), "target": [t for _ in NM for t, _ in TG], "h": [int(h) for _ in NM for _, h in TG], "b_null": nm})
        for p, w in enumerate(("is", "oos", "ctrl")):
            x, by = combine(real[:6] if p == 0 else real, p); m, se, _ = lib.nw_t(x, 2); m = m - nm; se = np.hypot(se, ns); d[f"b_{w}"], d[f"t_{w}"], d[f"blocks_{w}"] = m, m / se, len(x)
            if p == 0:
                d["same_sign_is"] = (np.sign(by.reshape(-1, k) - nm) == np.sign(m)).sum(0)
        x = np.concatenate([combine(real, p)[0] for p in (1, 2)]); m, se, _ = lib.nw_t(x, 2); d["b_post"], d["t_post"] = m - nm, (m - nm) / np.hypot(se, ns); d["blocks_post"] = len(x); d.to_parquet(WORK / f"causal_{tf}.parquet"); print(tf, "готово", flush=True)


def confirm(d):
    d["p_is"] = 2 * sps.t.sf(d.t_is.abs(), d.blocks_is - 1); d["q_is"] = lib.fdr_by(d.p_is.to_numpy())
    for w in ("oos", "ctrl", "post"):
        d[f"p1_{w}"] = sps.t.sf(d[f"t_{w}"] * np.sign(d.b_is), d[f"blocks_{w}"] - 1)
    d["confirmed"] = (d.q_is < .05) & (d.same_sign_is >= 5) & np.where(d.tf == "D1", d.p1_post < .025, (d.p1_oos < .05) & (d.p1_ctrl < .05)); return d


def collect():
    d = pd.concat(pd.read_parquet(f) for tf in ("M1", "M10", "H1", "D1") if (f := WORK / f"causal_{tf}.parquet").exists()); d = d[np.isfinite(d.t_is) & np.isfinite(d.t_oos)].reset_index(drop=True); d["group"] = [feats.NAME[f][1] for f in d.feature]
    d = confirm(d); d.to_csv(RES / "causal_tests.csv", index=False, float_format="%.5g"); print(d.groupby(["tf", "target"]).agg(n=("confirmed", "size"), is_=("q_is", lambda s: (s < .05).sum()), ok=("confirmed", "sum")).unstack(0).to_string())
    c = d[d.confirmed & d.target.isin(["dir", "cont"])]; print(c.assign(a=c.b_is.abs()).sort_values("a", ascending=False).groupby(["tf", "target"]).head(9).sort_values(["tf", "target"])[["tf", "feature", "target", "h", "b_is", "b_oos", "b_ctrl", "t_is", "b_null", "same_sign_is"]].round(3).to_string())


if __name__ == "__main__":
    collect() if "collect" in sys.argv else main(sys.argv[1].split(","), int(os.environ.get("NPROC", 3)))
