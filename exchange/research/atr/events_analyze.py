"""Условные вероятности событий по состояниям ATR: сводные таблицы с кластеризацией по дням и поправкой BY.

Состояние — терциль/дециль признака по границам IS внутри инструмента (для TTF и COFFEE — их собственные границы).
Эффект — разность вероятностей крайних децилей (d9 − d0) поверх точного мартингального нуля; стандартная ошибка —
по дням (кластеры объединяют инструменты: одна дата — один кластер)."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats as sps

import events as ev
import lib

FE = list(ev.FE)
PN = {0: "is", 1: "oos", 2: "ctrl"}


def deciles(d, f, k=10):
    g = np.full(len(d), -1)
    for t, ix in d.groupby("inst").indices.items():
        v = d[f].to_numpy()[ix]; m = (d.period.to_numpy()[ix] == 0) if t in lib.CORE else np.ones(len(ix), bool)
        if np.isfinite(v[m]).sum() < 5 * k:
            continue
        e = np.nanquantile(v[m], np.arange(1, k) / k); q = np.searchsorted(e, v, side="right"); q[~np.isfinite(v)] = -1; g[ix] = q
    return g


def cl(y, day):
    """Среднее и ст. ошибка с кластерами по дням."""
    n = len(y)
    if n < 20:
        return np.nan, np.nan, n
    m = y.mean(); u, inv = np.unique(day, return_inverse=True); s = np.bincount(inv, y - m); return m, np.sqrt((s ** 2).sum()) / n, n


def contrast(d, y, name, feats=FE, k=10):
    """d9 − d0 и линейный тренд по децилям для каждого признака, по периодам."""
    rows, cells = [], []; day = d.day.to_numpy().astype("datetime64[D]").astype(int); per = d.period.to_numpy(); y = np.asarray(y, float)
    core = d.inst.isin(lib.CORE).to_numpy()
    for f in feats:
        g = deciles(d, f, k); r = {"test": name, "feature": f}
        for p, nm in PN.items():
            m = (per == p) & (g >= 0) & (core | (p > 0)) & np.isfinite(y)
            if m.sum() < 100:
                continue
            for q in range(k):
                a = m & (g == q); mu, se, n = cl(y[a], day[a]); cells.append((name, f, nm, q, mu, se, n))
            x = (g[m] - (k - 1) / 2) / (k - 1); yy = y[m]; xc = x - x.mean(); b = (xc * yy).sum() / (xc ** 2).sum()
            e = (yy - yy.mean() - b * xc) * xc; u, inv = np.unique(day[m], return_inverse=True)
            se = np.sqrt((np.bincount(inv, e) ** 2).sum()) / (xc ** 2).sum(); r[f"b_{nm}"], r[f"t_{nm}"], r[f"n_{nm}"] = b, b / se, int(m.sum())
            if p == 0:
                sg = []
                for t in lib.CORE:
                    z = m & (d.inst == t).to_numpy()
                    if z.sum() > 100:
                        sg.append(np.sign(np.cov(g[z], y[z])[0, 1]))
                r["same_sign_is"], r["n_inst"] = int((np.array(sg) == np.sign(b)).sum()), len(sg)
        rows.append(r)
    return rows, cells


def calibrated(real, mir, fy, name, feats=FE, vol=False):
    """Контраст на реальном рынке минус тот же контраст на зеркальном: снимает смещение от дискретности баров."""
    rows, cells = contrast(real, fy(real), name, feats)
    m = {r["feature"]: r for r in contrast(mir, fy(mir), name, feats)[0]}
    for r in rows:
        q = m.get(r["feature"], {}); r["b_null"], sn = q.get("b_is", 0.0), abs(q.get("b_is", 0.0) / q["t_is"]) if q.get("t_is") else 0.0
        r["volatility_only"] = vol
        for w in PN.values():
            if f"b_{w}" in r:
                raw, se = r[f"b_{w}"], abs(r[f"b_{w}"] / r[f"t_{w}"]) if r[f"t_{w}"] else np.nan
                r[f"raw_{w}"] = raw
                if not vol:                       # для чистой волатильности зеркало сохраняет эффект по построению
                    r[f"b_{w}"] = raw - r["b_null"]; r[f"t_{w}"] = r[f"b_{w}"] / np.hypot(se, sn)
    return rows, cells


def per_tf(tf):
    R, C, S = [], [], []
    add = lambda rc: (R.extend(rc[0]), C.extend(rc[1]))
    M = {k: pd.read_parquet(lib.WORK / f"mv_{k}_{tf}.parquet") for k in ("race", "pull", "brk", "rev")}
    r = ev.read("race", tf); r = r[r.period >= 0]; md = r["T"].median(); mr = M["race"]
    dec, mdec = r[r.y != 0], mr[mr.y != 0]
    add(calibrated(dec, mdec, lambda d: (d.y == 1) - .5, f"trend_cont|{tf}", FE + ["age", "dist", "dd"]))
    add(calibrated(r, mr, lambda d: d.g, f"trend_drift|{tf}"))
    add(calibrated(r, mr, lambda d: (d["T"] > md) * 1.0, f"trend_stall|{tf}", vol=True))
    gd = deciles(dec, "dist", 5); ga = deciles(dec, "atr_pct250", 5); day = dec.day.to_numpy().astype("datetime64[D]").astype(int)
    for pn, mk in (("is", (dec.period == 0) & dec.inst.isin(lib.CORE)), ("post", dec.period > 0)):
        for i in range(5):
            for j in range(5):
                m = mk.to_numpy() & (gd == i) & (ga == j); mu, se, n = cl(((dec.y == 1) - .5).to_numpy()[m], day[m]); S.append(("dist×atr_pct", tf, pn, i, j, mu, se, n))
    p = ev.read("pull", tf); p = p[p.period >= 0]
    for lv in (.3, .5, .7):
        sub = lambda d: d[np.isclose(d.level, lv)]
        add(calibrated(sub(p), sub(M["pull"]), lambda q: (q.y == 1).to_numpy() - q.null.to_numpy(), f"pull{lv}|{tf}", FE + ["pull_vol", "age"]))
    k = ev.read("brk", tf); k = k[k.period >= 0]
    for N in (20, 50, 100):
        sub = lambda d: d[(d.N == N) & (d.y != 0)]
        add(calibrated(sub(k), sub(M["brk"]), lambda q: (q.y == 1) - .5, f"break{N}|{tf}", FE + ["W_atr", "over", "pre_pct"]))
    v = ev.read("rev", tf); v = v[v.period >= 0]; sub = lambda d: d[(d.N == 20) & np.isclose(d.k, 2.5)]
    add(calibrated(sub(v), sub(M["rev"]), lambda q: q.g, f"revert20k2.5|{tf}"))
    for (N, kk), z in v.groupby(["N", "k"]):
        for pn, m in (("is", (z.period == 0) & z.inst.isin(lib.CORE)), ("oos", z.period == 1), ("ctrl", z.period == 2)):
            zz = z[m]; mu, se, n = cl(zz.g.to_numpy(float), zz.day.to_numpy().astype("datetime64[D]").astype(int))
            S.append(("rev_bounds", tf, pn, int(N), float(kk), mu, se, n))
        zz = M["rev"]; zz = zz[(zz.N == N) & np.isclose(zz.k, kk)]
        S.append(("rev_bounds", tf, "mirror", int(N), float(kk), zz.g.mean(), np.nan, len(zz)))
    return R, C, S


def main():
    with ProcessPoolExecutor(3) as ex:
        z = list(ex.map(per_tf, ev.TF))
    R, C, S = ([q for part in z for q in part[i]] for i in range(3))
    d = pd.DataFrame(R)
    for w in PN.values():
        d[f"p_{w}"] = 2 * sps.norm.sf(d[f"t_{w}"].abs())
    d["tf"] = d.test.str.split("|").str[1]; d["kind"] = d.test.str.split("|").str[0]; d["q_is"] = lib.fdr_by(d.p_is.to_numpy())
    for w in ("oos", "ctrl"):
        d[f"p1_{w}"] = sps.norm.sf(d[f"t_{w}"] * np.sign(d.b_is))
    d["confirmed"] = (d.q_is < .05) & (d.p1_oos < .05) & (d.p1_ctrl < .05) & (d.same_sign_is >= np.minimum(5, d.n_inst))
    d.to_csv(lib.RES / "event_tests.csv", index=False)
    pd.DataFrame(C, columns="test feature win decile effect se n".split()).to_parquet(lib.RES / "event_cells.parquet")
    pd.DataFrame(S, columns="surface tf win i j effect se n".split()).to_csv(lib.RES / "event_surfaces.csv", index=False)
    # безусловные уровни против зеркального рынка
    M = ev.read("mirror"); real = []
    for tf in ev.TF:
        e, p, k, v = (ev.read(q, tf) for q in ("ep", "pull", "brk", "rev"))
        for t in lib.INST:
            a = e[e.inst == t]; b = p[(p.inst == t) & np.isclose(p.level, .5)]; c = k[(k.inst == t) & (k.N == 50)]; r = v[(v.inst == t) & (v.N == 20) & np.isclose(v.k, 2.5)]
            real.append({"inst": t, "tf": tf, "n_trends": len(a), "over_mean": a.over.mean(), "bars_median": a.bars.median(), "p_over1": (a.over > 1).mean(),
                         "p_over2": (a.over > 2).mean(), "total_mean": a.total.mean(), "pull": (b.y == 1).mean(), "brk_true": (c.y == 1).sum() / max((c.y != 0).sum(), 1),
                         "brk_g": c.g.mean(), "rev_p": (r.y == 1).mean(), "rev_g": r.g.mean()})
    real = pd.DataFrame(real); mt = [c for c in real if c not in ("inst", "tf")]; out = []
    for tf in ev.TF:
        for t in ("CORE",) + lib.INST:
            pool = lib.CORE if t == "CORE" else (t,)
            a = real[(real.tf == tf) & real.inst.isin(pool)][mt].mean(); z = M[(M.tf == tf) & M.inst.isin(pool)].groupby("r")[mt].mean()
            for c in mt:
                out.append((tf, t, c, a[c], z[c].mean(), z[c].std(ddof=1), (a[c] - z[c].mean()) / z[c].std(ddof=1), len(z)))
    pd.DataFrame(out, columns="tf inst metric real null null_sd z paths".split()).to_csv(lib.RES / "trend_flat_vs_mirror.csv", index=False)
    # кривые выживаемости трендов по перцентилю ATR в момент подтверждения; журнал эпизодов
    E = ev.read("ep"); E = E[E.period >= 0]; km = []
    for tf in ev.TF:
        z = E[E.tf == tf]; g = deciles(z, "atr_pct250", 3)
        for ter in (-1, 0, 1, 2):
            m = (g == ter) if ter >= 0 else np.ones(len(z), bool)
            for u in np.arange(0, 6.01, .25):
                km.append((tf, ter, "over", u, (z.over[m] >= u).mean(), int(m.sum())))
            for u in (1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000):
                km.append((tf, ter, "bars", u, (z.bars[m] >= u).mean(), int(m.sum())))
    pd.DataFrame(km, columns="tf tercile axis x S n".split()).to_csv(lib.RES / "trend_survival.csv", index=False)
    X = ev.read("trans").groupby(["tf", "kind", "tercile", "period", "from", "to"]).n.sum().reset_index(); X.to_csv(lib.RES / "transitions.csv", index=False)
    F = ev.read("flat"); fl = []
    for (tf, kd), z in F[F.period >= 0].groupby(["tf", "kind"]):
        for u in (1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40, 50, 60, 80, 100):
            a = (z.len >= u).sum(); fl.append((tf, kd, u, a / len(z), ((z.len >= u + 5).sum() / a) if a > 30 else np.nan, int(a)))
    pd.DataFrame(fl, columns="tf kind len S p_next5 n".split()).to_csv(lib.RES / "flat_survival.csv", index=False)
    print(d.groupby(["kind", "tf"]).agg(n=("q_is", "size"), is_=("q_is", lambda s: (s < .05).sum()), ok=("confirmed", "sum")).unstack().to_string())
    c = ["test", "feature", "b_null", "b_is", "t_is", "b_oos", "t_oos", "b_ctrl", "t_ctrl", "q_is", "same_sign_is", "n_is"]
    print(d[d.confirmed & ~d.volatility_only][c].round(3).to_string()); print(d[(d.q_is < .05) & ~d.confirmed & ~d.volatility_only][c].round(3).head(40).to_string())


if __name__ == "__main__":
    main()
