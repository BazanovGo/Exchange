"""HMM, кластеризация, взаимная информация, структурные сдвиги, байесовские оценки, прогноз волатильности."""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy import stats as sps
from scipy.special import logsumexp
from sklearn.cluster import KMeans

import lib
from ml import ATR, panel

warnings.simplefilter("ignore")


def filtered(m, X):
    """Вероятности состояний только по прошлому и настоящему (сглаживание вперёд-назад видело бы будущее)."""
    lp = m._compute_log_likelihood(X); lt = np.log(m.transmat_ + 1e-12); a = np.log(m.startprob_ + 1e-12) + lp[0]; out = np.empty_like(lp)
    for i in range(len(X)):
        if i:
            a = logsumexp(a[:, None] + lt, axis=0) + lp[i]
        a = a - logsumexp(a); out[i] = a
    return np.exp(out)


def hmm_job(arg):
    t, tf, kind = arg; b = lib.load(t, tf); F = lib.features(b); x = np.log(b.c); r = np.diff(x, prepend=x[0])
    s = lib.r_mean_std(r, 100)[1]
    X = np.c_[F.season_fs, F.atr_z100] if kind == "atr" else np.c_[r / lib.lag(s, 1)]
    fw = lib.forward(b.h, b.l, b.c, np.array([20])); a = np.exp(F.natr.to_numpy(float))
    ok = np.isfinite(X).all(1) & np.isfinite(s) & (s > 0); X = np.clip(X, -8, 8); per = b.period
    is_ = ok & (b.t < lib.OOS); best = None
    for sd in range(3):
        m = GaussianHMM(3, "full" if kind == "atr" else "diag", n_iter=60, random_state=sd, tol=1e-3).fit(X[is_][-15000:]); v = m.score(X[is_][-15000:])
        if best is None or v > best[0]:
            best = (v, m)
    m = best[1]; v = np.array([m.means_[k][0] if kind == "atr" else m.covars_[k].ravel()[0] for k in range(3)]); o = np.argsort(v)
    P = filtered(m, X[ok])[:, o]; z = np.full(b.n, -1); z[ok] = P.argmax(1); mom = np.sign(x - lib.lag(x, 20)); q = []
    for p in (0, 1, 2):
        for k in (-1, 0, 1, 2):
            w = (per == p) & (z >= 0) & ((z == k) | (k < 0)) & np.isfinite(fw[0, 0]) & (mom != 0)
            if w.sum() < 50:
                continue
            f = fw[:, 0][:, w].astype(float); nx = z[np.minimum(np.flatnonzero(w) + 1, b.n - 1)]
            q.append((t, tf, kind, p, k, int(w.sum()), float((z[(per == p) & (z >= 0)] == k).mean()) if k >= 0 else 1.0, float((nx == k).mean()) if k >= 0 else np.nan,
                      f[1].mean() / np.nanmean(s[w]), f[2].mean(), (f[0] * mom[w] / a[w]).mean() / np.sqrt(20), (f[0] * mom[w] > 0).mean(), (f[0] > 0).mean(),
                      sps.kurtosis(np.clip(f[0] / a[w], -40, 40))))
    tm = m.transmat_[np.ix_(o, o)]
    return q, [(t, tf, kind, i, j, tm[i, j]) for i in range(3) for j in range(3)]


def mi(x, y, k=10):
    c = np.zeros((k, k)); np.add.at(c, (x, y), 1); p = c / c.sum(); a, b = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nansum(p * np.log(p / (a * b)))


def mi_job(arg):
    """Взаимная информация (наты) на 10×10 рангах внутри квартала; нуль — циклические сдвиги признака ≥ 60 дней."""
    t, tf = arg; b = lib.load(t, tf); F = lib.features(b); x = np.log(b.c); fw = lib.forward(b.h, b.l, b.c, np.array([1, 5, 20])); m = b.period == 0
    mom = np.sign(x - lib.lag(x, 20)); Y = {}
    for i, h in enumerate((1, 5, 20)):
        Y |= {("dir", h): fw[0, i], ("cont", h): fw[0, i] * mom, ("rv", h): fw[1, i], ("er", h): fw[2, i]}
    qk = pd.Index(b.t.to_period("Q").astype(str)); ok = m & F.notna().all(axis=1).to_numpy() & np.isfinite(fw[0, 2]); st = 5 if tf == "H1" else 1
    ix = np.flatnonzero(ok)[::st]; g = qk[ix]
    bn = lambda v: np.minimum((pd.Series(v[ix]).groupby(g).rank(pct=True).to_numpy() * 10 - 1e-9).astype(int), 9)
    rng = np.random.default_rng(1); out = []; n = len(ix); sh = rng.integers(n // 20, n - n // 20, 60); yb = {k: bn(np.asarray(v, float)) for k, v in Y.items()}
    for f in F:
        if f == "tod" and tf == "D1":
            continue
        xb = bn(F[f].to_numpy(float))
        for k, y in yb.items():
            r = mi(xb, y); nu = np.array([mi(np.roll(xb, s), y) for s in sh]); out.append((t, tf, f, *k, r - nu.mean(), (r - nu.mean()) / nu.std(ddof=1), n))
    return out


def cusum_job(t):
    """Структурные сдвиги ln ATR14 на D1 (PELT, L2, штраф BIC-типа) и что происходит после них. Точка сдвига известна
    лишь задним числом, поэтому таблица описательная; причинный аналог — сигнал CUSUM."""
    import ruptures as rpt
    b = lib.load(t, "D1"); F = lib.features(b); y = F.natr.dropna(); v = y.to_numpy(float); n = len(v)
    s2 = np.var(np.diff(v)) * 14; bk = rpt.Pelt(model="l2", min_size=20, jump=5).fit(v[:, None]).predict(pen=3 * np.log(n) * s2)
    seg = [(t, str(y.index[a].date()), str(y.index[e - 1].date()), e - a, float(np.exp(v[a:e].mean()) * 100)) for a, e in zip([0] + bk[:-1], bk)]
    x = np.log(b.c); fw = lib.forward(b.h, b.l, b.c, np.array([20])); z = F.atr_z100.to_numpy(float); cu = 0.; cd = 0.; ev = []
    for i in range(b.n):
        if not np.isfinite(z[i]):
            continue
        d = np.clip(z[i], -4, 4); cu, cd = max(0, cu + d - 1), max(0, cd - d - 1)
        if cu > 8 or cd > 8:
            ev.append((t, "рост" if cu > 8 else "падение", int(b.period[i]), float(fw[2, 0, i]), float(fw[1, 0, i] / np.exp(F.rv100.iloc[i])), float(abs(fw[0, 0, i]) / np.exp(F.natr.iloc[i])))); cu = cd = 0.
    return seg, ev


def vol_job(t):
    """Прогноз дневной реализованной волатильности (по M5): добавляет ли ATR к HAR-RV?"""
    m = lib.load(t, "M5"); r = pd.Series(np.log(m.c), m.t).diff(); rv = np.sqrt((r ** 2).groupby(r.index.normalize()).sum()); d = lib.load(t, "D1"); F = lib.features(d)
    lr = np.log(rv.reindex(d.t).to_numpy() + 1e-6); c = pd.Series(lr); out = []; c2 = pd.Series(np.log(np.abs(np.diff(np.log(d.c), prepend=np.nan)) + 1e-4))
    ew = 0.5 * np.log(pd.Series(np.diff(np.log(d.c), prepend=np.nan) ** 2).ewm(alpha=.06).mean() + 1e-10); V = {
        "RW": [c], "EWMA": [ew], "ATR": [F.natr.reset_index(drop=True)], "ATR3": [pd.Series(np.log(lib.atr(d, p) / d.c)) for p in (2, 14, 50)],
        "HAR": [c, c.rolling(5).mean(), c.rolling(22).mean()]}
    V["HAR+ATR"] = V["HAR"] + V["ATR3"]
    for h in (1, 5, 20):
        y = pd.Series(np.log(np.sqrt(pd.Series(np.exp(2 * lr)).rolling(h).mean())).shift(-h).to_numpy()); e = {}
        for k, X in V.items():
            Z = pd.concat(X, axis=1).to_numpy(float); ok = np.isfinite(Z).all(1) & np.isfinite(y); tr = ok & (d.t < lib.OOS)
            tr[max(0, np.searchsorted(d.t, lib.OOS) - h):] = False; A = np.c_[np.ones(len(Z)), Z]; bt = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]; p = A @ bt
            e[k] = np.where(ok, y - p, np.nan); s2 = np.nanvar(e[k][tr]); ql = np.exp(2 * (y - p) - 2 * s2) - 2 * (y - p) + 2 * s2 - 1
            for nm, w in (("is", tr), ("oos", ok & (d.t >= lib.OOS) & (d.t < lib.CTRL)), ("ctrl", ok & (d.t >= lib.CTRL))):
                if w.sum() > 60:
                    out.append((t, h, k, nm, int(w.sum()), 1 - np.nansum(e[k][w] ** 2) / np.sum((y[w] - y[tr].mean()) ** 2), float(np.nanmean(ql[w]))))
        w = np.asarray(d.t >= lib.OOS) & np.isfinite(e["HAR"]) & np.isfinite(e["HAR+ATR"]) & np.isfinite(e["ATR3"])
        for k in ("HAR+ATR", "ATR3"):
            df = e["HAR"][w] ** 2 - e[k][w] ** 2; out.append((t, h, f"DM {k} против HAR", "post", int(w.sum()), float(lib.nw_t(df, h + 2)[2][0]), np.nan))
    return out


def kmeans(tf):
    d = panel(tf); tr = d.inst.isin(lib.CORE) & (d.period == 0); f = ["atr_pct250", "atr_z100", "fs_5_50", "roc20", "compress", "volvol", "tr_ac1", "atr_rv", "season", "shock"]
    mu, sd = d.loc[tr, f].mean(), d.loc[tr, f].std(); Z = ((d[f] - mu) / sd).clip(-4, 4); k = KMeans(5, n_init=5, random_state=0).fit(Z[tr].iloc[::3]); d["k"] = k.predict(Z)
    o = np.argsort(k.cluster_centers_[:, 0]); d["k"] = np.argsort(o)[d.k]; rows = []
    for p, z in d[d.period >= 0].groupby("period"):
        for c, y in z.groupby("k"):
            rows.append({"tf": tf, "period": p, "cluster": c, "n": len(y), "share": len(y) / len(z), **{g: y[g].mean() for g in ("trend", "flat", "volup", "cont", "up")}, **{f"c_{q}": float(k.cluster_centers_[o[c]][i]) for i, q in enumerate(f)}})
    return rows


def bayes():
    """Иерархическая бета-биномиальная оценка P(продолжения) по ячейкам терцилей ATR × инструмент и байес-фактор
    против p = 0.5 на прореженных (неперекрывающихся) наблюдениях."""
    from scipy.optimize import minimize
    from scipy.special import betaln, gammaln
    rows = []
    for tf in ("H1", "D1"):
        d = panel(tf); d = d[(d.period == 0) & d.inst.isin(lib.CORE)]; d = d.iloc[::1]; d = d[d.i % 20 == 0]
        d["ter"] = np.minimum(d.atr_pct250 // 33.4, 2).astype(int); d["ft"] = (d.fs_5_50 > 0).astype(int)
        c = d.groupby(["inst", "ter", "ft"]).cont.agg(["sum", "size"]).reset_index(); k, n = c["sum"].to_numpy(float), c["size"].to_numpy(float)
        nl = lambda q: -np.sum(betaln(k + np.exp(q[0]), n - k + np.exp(q[1])) - betaln(np.exp(q[0]), np.exp(q[1])))
        q = np.exp(np.clip(minimize(nl, [4, 4], bounds=[(0, 9), (0, 9)]).x, 0, 9)); po = sps.beta(k + q[0], n - k + q[1])
        lbf = betaln(k + 20, n - k + 20) - betaln(20, 20) + n * np.log(2)
        c["tf"], c["raw"], c["post"], c["lo"], c["hi"], c["bf10"], c["p_gt_half"] = tf, k / n, po.mean(), po.ppf(.025), po.ppf(.975), np.exp(lbf), 1 - po.cdf(.5); c["prior_a"], c["prior_b"] = q; rows.append(c)
    return pd.concat(rows)


if __name__ == "__main__":
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    with ProcessPoolExecutor(w) as ex:
        a = ex.map(hmm_job, [(t, tf, k) for tf in ("H1", "D1") for t in lib.CORE for k in ("atr", "ret")]); b = ex.map(mi_job, [(t, tf) for tf in ("H1", "D1") for t in lib.CORE])
        c = ex.map(cusum_job, lib.INST); e = ex.map(vol_job, lib.CORE); a, b, c, e = list(a), list(b), list(c), list(e)
    pd.DataFrame([r for q in a for r in q[0]], columns="inst tf kind period state n share stay rv_ratio er zcont p_cont p_up kurt".split()).to_csv(lib.RES / "hmm_states.csv", index=False)
    pd.DataFrame([r for q in a for r in q[1]], columns="inst tf kind from to p".split()).to_csv(lib.RES / "hmm_transitions.csv", index=False)
    pd.DataFrame([r for q in b for r in q], columns="inst tf feature target h mi z n".split()).to_csv(lib.RES / "mutual_info.csv", index=False)
    pd.DataFrame([r for q in c for r in q[0]], columns="inst start end days natr_pct".split()).to_csv(lib.RES / "changepoints.csv", index=False)
    pd.DataFrame([r for q in c for r in q[1]], columns="inst side period er20 rv_ratio move_atr".split()).to_csv(lib.RES / "cusum_events.csv", index=False)
    pd.DataFrame([r for q in e for r in q], columns="inst h model win n r2 qlike".split()).to_csv(lib.RES / "vol_forecast.csv", index=False)
    pd.DataFrame(kmeans("H1") + kmeans("D1")).to_csv(lib.RES / "clusters.csv", index=False); bayes().to_csv(lib.RES / "bayes_cells.csv", index=False)
    h = pd.read_csv(lib.RES / "hmm_states.csv"); print(h.groupby(["kind", "tf", "period", "state"])[["share", "stay", "rv_ratio", "er", "zcont", "p_cont"]].mean().round(3).to_string())
    m = pd.read_csv(lib.RES / "mutual_info.csv"); print(m.groupby(["tf", "target", "h"]).agg(mi=("mi", "max"), med=("mi", "median"), z=("z", "median")).round(4).to_string())
    v = pd.read_csv(lib.RES / "vol_forecast.csv"); print(v.groupby(["h", "model", "win"]).r2.mean().unstack().round(3).to_string())
    print(pd.read_csv(lib.RES / "clusters.csv").iloc[:, :10].round(3).to_string()); print(pd.read_csv(lib.RES / "bayes_cells.csv").round(3).to_string())
