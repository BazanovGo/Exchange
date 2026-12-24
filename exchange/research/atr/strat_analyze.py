"""Отбор на IS, локальное уточнение, OOS и контроль, walk-forward, CPCV, PBO, SPA, DSR, издержки, добавленная
ценность ATR, нулевые траектории.

Портфель: месячный результат каждой стратегии делится на месячную волатильность инструмента на IS (для TTF и COFFEE —
их собственную) и умножается на 3%; доходности усредняются по доступным инструментам CORE."""
import itertools
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats as sps

import lib
import strat

sys.path.insert(1, str(lib.HERE.parent / "ma_crossover_5m"))
from robust import deflated_sharpe, effective_trials, pbo_cscv, reality_check_spa  # noqa: E402

warnings.simplefilter("ignore")
COST = {"zero": (0, 0), "optimistic": (0, .5), "base": (1, 1), "stress": (2, 2)}   # (б.п., тики) на сторону
MONTHS = pd.period_range("2015-01", "2026-12", freq="M"); T = len(MONTHS)
I0, O0, C0 = 0, MONTHS.get_loc(pd.Period("2025-01")), MONTHS.get_loc(pd.Period("2026-01"))
WIN = {"is": slice(I0, O0), "oos": slice(O0, C0), "ctrl": slice(C0, T)}
SIDES = ("L", "S", "LS")


def sigma(t):
    b = lib.load(t, "D1"); r = pd.Series(np.log(b.c), b.t).diff(); m = r.index < lib.OOS
    return float((r[m] if m.sum() > 200 else r).std() * np.sqrt(21))


def align(A, months):
    """(cfg, 2, 4, m) → (cfg, 3 стороны, 4, T) c NaN вне истории."""
    i = MONTHS.get_indexer(pd.PeriodIndex(months, freq="M")); out = np.full(A.shape[:1] + (3, 4, T), np.nan, np.float32)
    out[:, 0][..., i], out[:, 1][..., i] = A[:, 0], A[:, 1]; out[:, 2][..., i] = A.sum(1); return out


def net(X, cost="base"):
    bp, tk = COST[cost]; return X[..., 0, :] - X[..., 1, :] * bp * 1e-4 - X[..., 2, :] * tk


def sharpe(x):
    n = np.isfinite(x).sum(-1); s = np.nanstd(x, -1, ddof=1)
    return np.where((s > 1e-9) & (n >= 6), np.nanmean(x, -1) / s * np.sqrt(12), np.nan)


def load(tf):
    D = {}
    for t in lib.INST:
        z = np.load(lib.WORK / f"st_{t}_{tf}.npz")
        D[t] = {c: align(z[c], z["months"]) for c in strat.GRID}
    return D


def neighbours(g):
    """Соседи по сетке: отличие на один шаг ровно по одному числовому параметру."""
    keys = list(g[0]); val = {k: sorted({p[k] for p in g}, key=lambda v: (isinstance(v, str), v)) for k in keys}
    pos = {tuple(p.values()): i for i, p in enumerate(g)}; out = []
    for i, p in enumerate(g):
        q = [i]
        for k in keys:
            if isinstance(p[k], str):
                continue
            j = val[k].index(p[k])
            for d in (-1, 1):
                if 0 <= j + d < len(val[k]):
                    n = pos.get(tuple({**p, k: val[k][j + d]}.values()))
                    if n is not None:
                        q.append(n)
        out.append(q)
    return out


def plateau(s, nb):
    s = np.nan_to_num(s, nan=-1.0); return np.array([(s[q[0]] + s[q].mean()) / 2 for q in nb])


def boot_sr(x, B=2000, block=4, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x); rng = np.random.default_rng(seed)
    if n < 6:
        return np.nan, np.nan, np.nan
    r = []
    for _ in range(B):
        st = rng.random(n) < 1 / block; st[0] = True; g = np.maximum.accumulate(np.where(st, np.arange(n), 0))
        r.append(x[(rng.integers(0, n, n)[g] + np.arange(n) - g) % n])
    r = np.array(r); s = r.std(1, ddof=1); sr = np.where(s > 0, r.mean(1) / np.maximum(s, 1e-12) * np.sqrt(12), 0)
    return *np.quantile(sr, [.025, .975]), float((np.sum(r.mean(1) <= 0) + 1) / (B + 1))


def portfolio(D, cls, sg, cost="base", pool=lib.CORE):
    z = np.stack([net(D[t][cls], cost) / sg[t] * .03 for t in pool]); return np.nanmean(z, 0)     # (cfg, side, T)


def describe(x, X=None, i=None):
    o = {}
    for k, w in WIN.items():
        o[f"sr_{k}"] = float(sharpe(x[w])); o[f"ret_{k}"] = float(np.nansum(x[w]) * 100)
    return o


LOCAL = {"trend": dict(fast=(.75, 1, 1.35), slow=(.75, 1, 1.35), trail=(.8, 1, 1.25), atrp=(.7, 1, 1.4)),
         "volbreak": dict(atrp=(.7, 1, 1.4), k=(.85, 1, 1.15), trail=(.8, 1, 1.25), tmax=(.7, 1, 1.4)),
         "squeeze": dict(don=(.75, 1, 1.35), norm=(.75, 1, 1.35), pct=(.75, 1, 1.35), trail=(.8, 1, 1.25)),
         "meanrev": dict(sma=(.75, 1, 1.35), k=(.9, 1, 1.12), stop=(.75, 1, 1.35)),
         "exhaust": dict(n=(.75, 1, 1.35), k=(.85, 1, 1.15), stop=(.8, 1, 1.25), tp=(.8, 1, 1.25)),
         "falsebrk": dict(don=(.75, 1, 1.35), back=(.67, 1, 1.34), stop=(.8, 1, 1.25), tp=(.8, 1, 1.25)),
         "switch": dict(thr=(.85, 1, 1.15), don=(.75, 1, 1.35), k=(.85, 1, 1.15), sma=(.75, 1, 1.35), trail=(.8, 1, 1.25)),
         "exits": dict(don=(.75, 1, 1.35), sl=(.8, 1, 1.25), tp=(.8, 1, 1.25), trail=(.8, 1, 1.25)),
         "sizing": dict(don=(.75, 1, 1.35), trail=(.8, 1, 1.25), look=(.7, 1, 1.4))}
INTS = {"fast", "slow", "atrp", "tmax", "don", "norm", "sma", "n", "back", "look", "hold"}


def refine_job(arg):
    t, tf, items = arg; cx = strat.Ctx(lib.load(t, tf)); out = []
    for cls, pts in items:
        A = np.stack([strat.run(cx, cls, p)[0] for p in pts]); out.append(align(A, cx.months.astype(str)))
    return out


def local_points(cls, p):
    ks = [k for k in LOCAL[cls] if p[k] not in (0, strat.INF)]; pts = []
    for m in itertools.product(*[LOCAL[cls][k] for k in ks]):
        q = dict(p)
        for k, f in zip(ks, m):
            q[k] = max(1, int(round(p[k] * f))) if k in INTS else float(p[k] * f)
        if q not in pts:
            pts.append(q)
    return pts


def main(tf):
    t0 = time.time(); D = load(tf); sg = {t: sigma(t) for t in lib.INST}; rng = np.random.default_rng(0)
    G = {c: strat.grid(c) for c in strat.GRID}; NB = {c: neighbours(G[c]) for c in G}
    P = {c: portfolio(D, c, sg) for c in G}
    summ, inst_sel, R = [], [], {"tf": tf}
    for c in G:
        for si, sd in enumerate(SIDES):
            for who in ("PORT",) + lib.INST:
                x = P[c][:, si] if who == "PORT" else net(D[who][c][:, si])
                s = {k: sharpe(x[:, w]) for k, w in WIN.items()}
                q = {"tf": tf, "cls": c, "side": sd, "who": who, "cfg": np.arange(len(x)), **{f"sr_{k}": v for k, v in s.items()}}
                src = lib.CORE if who == "PORT" else (who,)
                for k, w in WIN.items():
                    n = sum(np.nansum(D[t][c][:, si, 3][:, w], -1) for t in src)
                    q[f"n_{k}"] = n
                    if who != "PORT":
                        q[f"gross_bp_{k}"] = np.nansum(D[who][c][:, si, 0][:, w], -1) / np.maximum(n, 1) * 1e4
                summ.append(pd.DataFrame(q))
                if who in lib.CORE:                                   # отбор по одному инструменту
                    ok = q["n_is"] >= 30; pl = np.where(ok, plateau(s["is"], NB[c]), -9); b = int(np.argmax(pl))
                    inst_sel.append({"tf": tf, "cls": c, "side": sd, "inst": who, "cfg": b, "params": json.dumps(G[c][b]),
                                     "plateau_is": pl[b], "n_is": q["n_is"][b], "n_oos": q["n_oos"][b], "n_ctrl": q["n_ctrl"][b],
                                     **{f"sr_{k}": s[k][b] for k in s}, **{f"med_{k}": np.nanmedian(s[k]) for k in s}})
    summ = pd.concat(summ); fl = summ.select_dtypes("float64").columns; summ[fl] = summ[fl].astype("float32")
    summ.to_parquet(lib.WORK / f"sum_{tf}.parquet"); pd.DataFrame(inst_sel).to_parquet(lib.WORK / f"instsel_{tf}.parquet")
    # --- универсальные кандидаты: лучшее плато портфеля на IS, затем локальное уточнение
    cand = []
    for c in G:
        for si, sd in enumerate(SIDES):
            nt = sum(np.nansum(D[t][c][:, si, 3][:, WIN["is"]], -1) for t in lib.CORE)
            pl = np.where(nt >= 200, plateau(sharpe(P[c][:, si][:, WIN["is"]]), NB[c]), -9); b = int(np.argmax(pl))
            cand.append((c, si, sd, b, float(pl[b]), local_points(c, G[c][b])))
    with ProcessPoolExecutor(4) as ex:
        loc = dict(zip(lib.INST, ex.map(refine_job, [(t, tf, [(q[0], q[5]) for q in cand]) for t in lib.INST])))
    sel, series, n_local = [], {}, sum(len(q[5]) for q in cand)
    for j, (c, si, sd, b, plb, pts) in enumerate(cand):
        x = np.nanmean(np.stack([net(loc[t][j][:, si]) / sg[t] * .03 for t in lib.CORE]), 0); s = sharpe(x[:, WIN["is"]])
        nb = [[i] + [k for k, q in enumerate(pts) if sum(q[z] != p[z] for z in p) == 1] for i, p in enumerate(pts)]
        k = int(np.argmax(plateau(s, nb))); y = x[k]; key = f"{tf}|{c}|{sd}"; series[key] = y
        row = {"tf": tf, "cls": c, "side": sd, "params": json.dumps(pts[k]), "plateau_grid": plb, "local_n": len(pts),
               "local_share_pos_is": float((s > 0).mean()), "local_sr_min": float(np.nanmin(s)), "local_sr_med": float(np.nanmedian(s)), **describe(y)}
        for w in ("is", "oos", "ctrl"):
            row[f"lo_{w}"], row[f"hi_{w}"], row[f"p_{w}"] = boot_sr(y[WIN[w]], seed=j)
            tr = sum(np.nansum(loc[t][j][k, si, 3, WIN[w]]) for t in lib.CORE); row[f"n_{w}"] = float(tr)
            row[f"gross_bp_{w}"] = float(sum(np.nansum(loc[t][j][k, si, 0, WIN[w]]) for t in lib.CORE) / max(tr, 1) * 1e4)
            row[f"net_bp_{w}"] = float(sum(np.nansum(net(loc[t][j][k, si])[WIN[w]]) for t in lib.CORE) / max(tr, 1) * 1e4)
        for cs in COST:
            z = np.nanmean(np.stack([net(loc[t][j][k, si], cs) / sg[t] * .03 for t in lib.CORE]), 0)
            for w in WIN:
                row[f"sr_{w}_{cs}"] = float(sharpe(z[WIN[w]]))
        for t in lib.INST:
            z = net(loc[t][j][k, si]); row[f"{t}_is"], row[f"{t}_post"] = float(sharpe(z[WIN["is"]])), float(sharpe(z[O0:]))
        z = y[np.isfinite(y)]; e = np.cumsum(z); row["maxdd_pct"] = float((np.maximum.accumulate(e) - e).max() * 100)
        # Монте-Карло просадки: стационарный бутстрэп месяцев
        mc = []
        for _ in range(1000):
            st = rng.random(len(z)) < .25; st[0] = True; g = np.maximum.accumulate(np.where(st, np.arange(len(z)), 0))
            e = np.cumsum(z[(rng.integers(0, len(z), len(z))[g] + np.arange(len(z)) - g) % len(z)]); mc.append((np.maximum.accumulate(e) - e).max())
        row["mc_dd95_pct"] = float(np.quantile(mc, .95) * 100); sel.append(row)
    # --- PBO, SPA, DSR по портфелю; walk-forward и CPCV
    big = np.concatenate([P[c].reshape(-1, T) for c in G]); lab = np.concatenate([np.repeat(c, P[c].shape[0] * 3) for c in G])
    big = np.nan_to_num(big); is_ = WIN["is"]; act = (big[:, is_] != 0).sum(1) >= 24; big, lab = big[act], lab[act]
    R["n_models"] = int(len(big)); R["n_local"] = n_local
    for nm, w in (("is", is_), ("all", slice(0, T - 0))):
        r = reality_check_spa(big, months=w, B=1000, seed=1); R[f"spa_{nm}"], R[f"rc_{nm}"], R[f"spa_t_{nm}"] = r["spa_p"], r["rc_p"], r["spa_stat"]
    R["pbo"] = {c: pbo_cscv(big[lab == c], n_blocks=12, n_splits=400, months=is_)["pbo"] for c in G}
    R["pbo_all"] = pbo_cscv(big, n_blocks=12, n_splits=400, months=is_)["pbo"]; R["n_eff"] = effective_trials(big, is_, 2000)
    v = np.nanvar(sharpe(big[:, is_]) / np.sqrt(12)); R["var_sr_month"] = float(v)
    for row in sel:
        y = np.nan_to_num(series[f"{tf}|{row['cls']}|{row['side']}"])
        N = 4 * (R["n_models"] + n_local)                                        # четыре таймфрейма
        row["dsr_is"] = deflated_sharpe(y[is_], N, v)["dsr"]; row["dsr_all"] = deflated_sharpe(y, N, v)["dsr"]
        row["dsr_neff"] = deflated_sharpe(y, 4 * R["n_eff"], v)["dsr"]; row["pbo"] = R["pbo"][row["cls"]]
    wf = []; wfs = {}
    for c in list(G) + ["all"]:
        X = big if c == "all" else big[lab == c]; o = np.full(T, np.nan); av = np.full(T, np.nan)
        for a in range(36, T, 6):
            tr = X[:, a - 36:a]; s = np.where((tr != 0).sum(1) >= 18, sharpe(tr), -9); k = int(np.nanargmax(np.nan_to_num(s, nan=-9)))
            o[a:a + 6] = X[k, a:a + 6]; av[a:a + 6] = X[:, a:a + 6].mean(0)
        wfs[f"{tf}|{c}"] = o; wf.append({"tf": tf, "cls": c, "sr_wf_pre": float(sharpe(o[36:O0])), "sr_wf_post": float(sharpe(o[O0:])),
                                        "sr_avg_pre": float(sharpe(av[36:O0])), "sr_avg_post": float(sharpe(av[O0:])),
                                        **dict(zip(("lo", "hi", "p"), boot_sr(o[36:])))})
        # CPCV: 8 смежных групп месяцев IS, 2 тестовые, эмбарго и purge по 1 месяцу с обеих сторон
        ed = np.linspace(0, O0, 9).astype(int); cv = []
        for u, w in itertools.combinations(range(8), 2):
            te = np.zeros(O0, bool); te[ed[u]:ed[u + 1]] = te[ed[w]:ed[w + 1]] = True
            near = np.convolve(te, [1, 1, 1], "same") > 0; s = np.nan_to_num(sharpe(X[:, :O0][:, ~near]), nan=-9); k = int(np.argmax(s))
            cv.append((s[k], float(sharpe(X[k, :O0][te]))))
        cv = np.array(cv, float); wf[-1].update(cpcv_train=float(np.nanmean(cv[:, 0])), cpcv_test=float(np.nanmean(cv[:, 1])),
                                                cpcv_test_pos=float((cv[:, 1] > 0).mean()))
    # --- добавленная ценность фильтров: тот же вход, тот же выход, отличается только фильтр
    ab = []
    for c, key, base in (("trend", "filt", "none"), ("meanrev", "filt", "none"), ("falsebrk", "filt", "none"), ("volbreak", "filt", "none"),
                         ("squeeze", "pct", 100), ("exhaust", "pct", 0), ("exits", "mode", "fixed"), ("sizing", "size", "const")):
        g = G[c]; pos = {tuple(p.values()): i for i, p in enumerate(g)}
        for v_ in sorted({p[key] for p in g}, key=str):
            if v_ == base:
                continue
            pr = [(i, pos.get(tuple({**p, key: base, **({"look": 100} if c == "sizing" else {})}.values()))) for i, p in enumerate(g) if p[key] == v_]
            pr = [q for q in pr if q[1] is not None]; i, j = map(list, zip(*pr))
            r = {"tf": tf, "cls": c, "param": key, "value": str(v_), "base": str(base), "pairs": len(pr)}
            Z = lambda ix: np.nan_to_num(np.stack([D[t][c][ix, 2] / sg[t] for t in lib.CORE])).sum((0, 1))      # (4, T)
            A, B_ = Z(i), Z(j)
            for w, sl in {"is": is_, "post": slice(O0, T)}.items():
                e = lambda q, ix=None: q[0, sl][ix if ix is not None else slice(None)].sum() / max(q[3, sl][ix if ix is not None else slice(None)].sum(), 1e-9)
                n = A[0, sl].shape[0]; d0 = e(A) - e(B_); bt = [e(A, ix) - e(B_, ix) for ix in (rng.integers(0, n, n) for _ in range(1000))]
                r[f"d_trade_{w}"] = d0 * 100; r[f"t_{w}"] = d0 / (np.std(bt) + 1e-12); r[f"base_trade_{w}"] = e(B_) * 100
                r[f"trades_share_{w}"] = float(A[3, sl].sum() / max(B_[3, sl].sum(), 1))
                r[f"d_sr_{w}"] = float(np.nanmean(sharpe(P[c][i, 2][:, sl]) - sharpe(P[c][j, 2][:, sl])))
            ab.append(r)
    cl = []
    for c in G:
        for cs in COST:
            x = portfolio(D, c, sg, cs)
            for si, sd in enumerate(SIDES):
                s = {k: sharpe(x[:, si][:, w]) for k, w in WIN.items()}
                cl.append({"tf": tf, "cls": c, "cost": cs, "side": sd, **{f"med_{k}": float(np.nanmedian(q)) for k, q in s.items()},
                           **{f"pos_{k}": float((q > 0).mean()) for k, q in s.items()}, "rho_is_oos": float(sps.spearmanr(s["is"], s["oos"], nan_policy="omit")[0]),
                           "rho_is_ctrl": float(sps.spearmanr(s["is"], s["ctrl"], nan_policy="omit")[0])})
    for k, v_ in (("sel", sel), ("wf", wf), ("abl", ab), ("cls", cl)):
        pd.DataFrame(v_).to_parquet(lib.WORK / f"sa_{k}_{tf}.parquet")
    pd.DataFrame({**series, **{f"WF|{k}": v_ for k, v_ in wfs.items()}}, index=MONTHS.astype(str)).to_parquet(lib.WORK / f"sa_series_{tf}.parquet")
    (lib.WORK / f"sa_meta_{tf}.json").write_text(json.dumps(R, default=float)); print(tf, R, round(time.time() - t0), "с", flush=True)


def null_job(arg):
    """Средний валовой результат сделки класса на реальном ряду и зеркальных траекториях."""
    t, tf, seeds = arg; b = lib.load(t, tf); sg = sigma(t); rng = np.random.default_rng(7); out = []
    pick = {c: [strat.grid(c)[i] for i in rng.choice(len(strat.grid(c)), 40, replace=False)] for c in strat.GRID}
    for s in seeds:
        cx = strat.Ctx(b if s < 0 else lib.mirror(b, np.random.default_rng(5000 + s)))
        for c, ps in pick.items():
            A = np.stack([strat.run(cx, c, p)[0] for p in ps]); mo = cx.months < pd.Period("2025-01")
            for w, m in (("is", mo), ("post", ~mo)):
                if m.any():
                    n = A[:, :, 3][..., m].sum(); out.append((t, tf, c, s, w, A[:, :, 0][..., m].sum() / max(n, 1) / sg * 100, n))
    return out


def nulls(n_paths):
    jobs = [(t, tf, list(range(-1, k)) if tf != "M15" else list(range(-1, k))) for tf, k in n_paths.items() for t in lib.CORE]
    with ProcessPoolExecutor(4) as ex:
        d = pd.DataFrame([r for q in ex.map(null_job, jobs) for r in q], columns="inst tf cls seed win g n".split())
    g = d.groupby(["tf", "cls", "win", "seed"]).g.mean().reset_index(); rows = []
    for (tf, c, w), z in g.groupby(["tf", "cls", "win"]):
        re = float(z[z.seed < 0].g.iloc[0]); nu = z[z.seed >= 0].g.to_numpy()
        rows.append({"tf": tf, "cls": c, "win": w, "real": re, "null_mean": nu.mean(), "null_sd": nu.std(ddof=1), "z": (re - nu.mean()) / nu.std(ddof=1),
                     "p2": float((np.sum(np.abs(nu - nu.mean()) >= abs(re - nu.mean())) + 1) / (len(nu) + 1)), "paths": len(nu)})
    pd.DataFrame(rows).to_csv(lib.RES / "strat_mirror_null.csv", index=False); print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "nulls":
        nulls({"H4": 200, "H1": 100, "M15": 30})
    else:
        main(sys.argv[1])
