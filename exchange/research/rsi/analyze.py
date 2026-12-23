"""Анализ поверхностей: выбор на IS по плато, геометрии, симметрии, гистерезис, перенос на OOS+CTRL, зеркальный нуль,
SPA, PBO, DSR, walk-forward и издержки.

select ТФ — по полным поверхностям; valid ТФ — по поквартальным рядам (прореженная сетка 24 × 19 × 19 × 8 = 69 312 систем);
variants — сглаживания, источники, адаптивные линии; collect — своды. Полная сетка из-за объёма рядов в SPA и PBO не входит:
вместо этого её максимум сравнивается с максимумом той же сетки на зеркальном рынке."""
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from scipy.stats import spearmanr

import engine as E
import surf
from osc import RES, WORK, lib, series

sys.path.insert(1, str(lib.HERE.parent / "ma_crossover_5m"))
from robust import deflated_sharpe, effective_trials, pbo_cscv, reality_check_spa  # noqa: E402

GEO = ("U > L", "U < L", "U = L"); PER = surf.PER; MECH = surf.MECH; KEEP = surf.KEEP
CN = sorted({int(round(2 * 125 ** (i / 23))) for i in range(24)} | {14}); CL = np.arange(5, 100, 5)


def label(m, a):
    t = {-1: "Short", 0: "Flat", 1: "Long"}; return ", ".join(f"{('U↑', 'U↓', 'L↑', 'L↓')[e]} → {t[x]}" for e, x in zip(m, a))


def over_n(x):
    """Среднее по периодам n ± 10%."""
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, 0, dtype=np.float64)]); a = np.searchsorted(PER, np.ceil(PER * .9)); b = np.searchsorted(PER, np.floor(PER * 1.1), side="right")
    return ((c[b] - c[a]) / (b - a).reshape(-1, *[1] * (x.ndim - 1))).astype(np.float32)


def smooth(x):
    return over_n(uniform_filter(x, (0, 7, 7), mode="nearest"))


def select(tf):
    A = np.load(WORK / f"surf_{tf}_rma.npy", mmap_mode="r"); rows = []; geo = []
    for i, (m, a) in enumerate(MECH):
        x = np.asarray(A[i], np.float32); p, q = smooth(x[:, 0]), smooth(x[:, 1])
        for g, M in enumerate(surf.GEO):
            z = np.where(M, p, -9); n, u, l = np.unravel_index(z.argmax(), z.shape); y0, y1 = x[:, 0][:, M], x[:, 1][:, M]
            rows.append(dict(tf=tf, mech=i, rule=label(m, a), geometry=GEO[g], n=n + 2, U=u + 1, L=l + 1, plateau_is=z[n, u, l], plateau_post=q[n, u, l], sr_is=x[n, 0, u, l], sr_post=x[n, 1, u, l], gross_is=x[n, 2, u, l], sides=x[n, 3, u, l], post_pct=(q[:, M] < q[n, u, l]).mean()))
            geo.append(dict(tf=tf, mech=i, geometry=GEO[g], pos_is=(y0 > 0).mean(), pos_post=(y1 > 0).mean(), pos_both=((y0 > 0) & (y1 > 0)).mean(), gross_pos=(x[:, 2][:, M] > 0).mean(), med_is=np.median(y0), med_post=np.median(y1), max_is=y0.max(), corr=np.corrcoef(y0.ravel(), y1.ravel())[0, 1]))
    pd.DataFrame(rows).to_parquet(WORK / f"select_{tf}.parquet"); pd.DataFrame(geo).to_parquet(WORK / f"geo_{tf}.parquet")
    K = np.stack([np.asarray(A[i][:, :, ::2, ::2], np.float32) for i in surf.KI]); q = lambda v, s: np.clip(np.round(v * s), -127, 127).astype(np.int8)
    np.savez_compressed(RES / f"maps_{tf}.npz", sr_is=q(K[:, :, 0], 25), sr_post=q(K[:, :, 1], 25), log_sides=q(np.log2(1 + K[:, :, 3]), 8), gross_is=q(np.sign(K[:, :, 2]) * np.log2(1 + np.abs(K[:, :, 2])), 12)); print("select", tf, flush=True)


def qjob(a):
    """Поквартальные валовой результат, издержки base и стороны прореженной сетки по портфелю."""
    tf, n = a; P = surf._P; cnt = np.maximum(sum(p["have"].astype(np.float32) for p in P.values()), 1); i = CL - 1; o = 0
    for p in P.values():
        x = E.levels(series(p["b"], n, "rma")); f = (p["w"] / cnt * p["have"])[:, None, None]; c = f * (p["tick"] + 1e-4)[:, None, None]; S = {m: tuple(z[..., i, :][..., i] for z in E.scan(x, p["lo"], p["q"], p["roll"], E.act(m))) for m in {m for m, _ in KEEP.values()}}; z = []
        for m, y in KEEP.values():
            w, v = E.weights(m, y); R, N = S[m]; s = np.einsum("qeful,ef->qul", N, v); z.append(np.stack([np.einsum("qeul,e->qul", R, w) * f, s * c, s / cnt[:, None, None]]))
        o = o + np.stack(z)
    return o.astype(np.float32)


def sr(x):
    s = x.std(-1, ddof=1); return np.where(s > 1e-9, 2 * x.mean(-1) / np.maximum(s, 1e-9), 0)


def valid(tf, nproc):
    f = WORK / f"quarters_{tf}.npy"
    if not f.exists():
        with ProcessPoolExecutor(nproc, initializer=surf.init, initargs=(tf, None, lib.CORE)) as ex:
            np.save(f, np.stack(list(ex.map(qjob, [(tf, n) for n in CN])), 1))
    Q = np.load(f); m, k = Q.shape[:2]; X = np.moveaxis(Q, 3, -1); net = X[:, :, 0] - X[:, :, 1]; F = net.reshape(-1, 48); T0 = 40; o = {"tf": tf, "models": len(F)}; keys = [(a, n, u, l) for a in KEEP for n in CN for u in CL for l in CL]
    act = (F[:, :T0] != 0).sum(1) >= 20; F = F[act]; keys = [x for x, y in zip(keys, act) if y]; r = reality_check_spa(F.astype(float), months=slice(0, T0), B=500, seed=1); o.update(spa_is=r["spa_p"], rc_is=r["rc_p"]); o["pbo"] = pbo_cscv(F, n_blocks=10, n_splits=252, months=slice(0, T0))["pbo"]
    s0, s1 = sr(F[:, :T0]), sr(F[:, T0:]); o["rank_is_post"] = spearmanr(s0, s1)[0]; o["n_eff"] = effective_trials(F, slice(0, T0), 1500); v = np.var(s0 / 2); b = int(s0.argmax()); o["best"] = str(tuple(map(str, keys[b]))); o["best_is"], o["best_post"] = s0[b], s1[b]; o["dsr_is"] = deflated_sharpe(F[b, :T0], 4 * 2440449 * 150, v)["dsr"]; o["dsr_neff"] = deflated_sharpe(F[b, :T0], 4 * o["n_eff"], v)["dsr"]
    w = np.zeros(48); av = np.zeros(48); pick = []
    for a in range(12, 48, 2):
        j = int(sr(F[:, a - 12:a]).argmax()); w[a:a + 2] = F[j, a:a + 2]; av[a:a + 2] = F[:, a:a + 2].mean(0); pick.append(keys[j])
    o.update(wf_pre=sr(w[12:T0]), wf_post=sr(w[T0:]), avg_pre=sr(av[12:T0]), avg_post=sr(av[T0:]), wf_pick=" ".join(f"{a}/{n}/{u}/{l}" for a, n, u, l in pick[-6:]))
    json.dump({k: v if isinstance(v, (str, int)) else float(v) for k, v in o.items()}, open(WORK / f"valid_{tf}.json", "w")); print({k: (round(float(v), 3) if isinstance(v, (float, np.floating, np.ndarray)) else v) for k, v in o.items()}, flush=True)


def null():
    """Максимум плато по полной сетке n × U × L восьми канонических механик: рынок против зеркал. p = (1 + число зеркал ≥ рынка) / (1 + зеркал)."""
    out = []
    for tf in ("M5", "M15", "H1", "H4"):
        f = WORK / f"stat_{tf}_rma.npy"
        if not (WORK / f"select_{tf}.parquet").exists():
            continue
        a = np.load(f); M = [np.load(g) for g in sorted(WORK.glob(f"stat_{tf}_rma_m*.npy")) if (e := g.with_name(g.name.replace("stat_", "surf_").replace(".npy", ".done.npy"))).exists() and np.load(e).all()]
        for nm, ix in (("8 механик", surf.KI), *((k, [MECH.index((m, tuple(x)))]) for k, (m, x) in KEEP.items())):
            for g in range(3):
                r = float(a[ix][:, :, g, 0, 6].max()); z = [float(b[ix][:, :, g, 0, 6].max()) for b in M]; h = float(a[ix][:, :, g, 0, 5].mean()); hz = [float(b[ix][:, :, g, 0, 5].mean()) for b in M]
                out.append(dict(tf=tf, mech=nm, geometry=GEO[g], plateau=r, mirrors=len(z), mirror_mean=np.mean(z) if z else np.nan, mirror_max=max(z, default=np.nan), p=(1 + sum(v >= r for v in z)) / (1 + len(z)) if z else np.nan, share_pos=h, mirror_share_pos=np.mean(hz) if hz else np.nan))
    d = pd.DataFrame(out); d.to_csv(RES / "null_max.csv", index=False, float_format="%.4g"); print(d.round(3).to_string())


def variants():
    """Сглаживания, источники, перцентильные линии, повторное сглаживание, StochRSI: лучшее плато IS и его судьба."""
    out = []
    for f in sorted(WORK.glob("surf_*.done.npy")):
        nm = f.name[5:-9]; tf, spec = nm.split("_", 1)
        if "_m" in spec or not np.load(f).all():
            continue
        A = np.load(f.with_name(f"surf_{nm}.npy"), mmap_mode="r"); ix = surf.KI if len(A) == 150 else range(8)
        for k, i in zip(KEEP, ix):
            x = np.asarray(A[i][:, :2], np.float32); p, q = smooth(x[:, 0]), smooth(x[:, 1]); n, u, l = np.unravel_index(p.argmax(), p.shape); out.append(dict(tf=tf, spec=spec.replace("-", ":"), mech=k, n=n + 2, U=u + 1, L=l + 1, plateau_is=p[n, u, l], plateau_post=q[n, u, l], pos_is=(x[:, 0] > 0).mean(), pos_post=(x[:, 1] > 0).mean(), classic_is=x[12, 0, 69, 29], classic_post=x[12, 1, 69, 29]))
    d = pd.DataFrame(out); d.to_csv(RES / "variants.csv", index=False, float_format="%.4g"); print(d[d.mech.isin(["mom", "con", "zone"])].pivot_table(index=["tf", "spec"], columns="mech", values=["plateau_is", "plateau_post", "classic_is", "classic_post"]).round(2).to_string())


def collect():
    tfs = [t for t in ("M5", "M15", "H1", "H4") if (WORK / f"select_{t}.parquet").exists()]; s = pd.concat(pd.read_parquet(WORK / f"select_{t}.parquet") for t in tfs); g = pd.concat(pd.read_parquet(WORK / f"geo_{t}.parquet") for t in tfs); s.to_csv(RES / "selected.csv", index=False, float_format="%.4g"); g.to_csv(RES / "geometry.csv", index=False, float_format="%.4g")
    print(s.sort_values("plateau_is", ascending=False).groupby(["tf", "geometry"], sort=False).head(3).round(2).to_string()); print(g.groupby(["tf", "geometry"], sort=False)[["pos_is", "pos_post", "pos_both", "gross_pos", "med_is", "med_post", "corr"]].mean().round(3).to_string())
    v = pd.DataFrame([json.load(open(WORK / f"valid_{t}.json")) for t in tfs if (WORK / f"valid_{t}.json").exists()]); v.to_csv(RES / "validation.csv", index=False, float_format="%.5g"); print(v.round(3).T.to_string())


if __name__ == "__main__":
    np.seterr(all="ignore"); warnings.simplefilter("ignore"); c = sys.argv[1]
    if c in ("null", "variants", "collect"):
        {"null": null, "variants": variants, "collect": collect}[c]()
    else:
        for t in sys.argv[2].split(","):
            select(t) if c == "select" else valid(t, int(os.environ.get("NPROC", 3)))
