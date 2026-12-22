"""Нелинейные зависимости: градиентный бустинг и логит с очищенной кросс-валидацией, SHAP и взаимодействия.

Вопрос: добавляют ли признаки ATR что-нибудь к признакам, которые ATR не используют? Три набора — base, ATR, both —
на одной и той же выборке (инструменты CORE вместе). Цели на горизонте 20 баров: trend / flat — режим по ER с порогами
зеркального рынка; volup — будущая реализованная волатильность выше текущей 100-барной; cont — продолжение хода
за 20 баров; up — рост."""
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

import lib

warnings.simplefilter("ignore")
H = 20
STEP = {"M10": 10, "H1": 4, "D1": 1}
BASE = list(lib.BASE_FEATURES) + ["mom20", "mom100"]
ATR = list(lib.ATR_FEATURES) + ["mom20_atr"]
SETS = {"base": BASE, "atr": ATR, "both": BASE + ATR}
GOALS = ("trend", "flat", "volup", "cont", "up")
LGB = dict(objective="binary", learning_rate=.03, num_leaves=15, min_child_samples=300, subsample=.7, subsample_freq=1,
           colsample_bytree=.5, reg_lambda=10.0, n_estimators=250, verbose=-1, n_jobs=2, random_state=0)


def panel(tf, insts=lib.INST):
    out = []
    for t in insts:
        b = lib.load(t, tf); F = lib.features(b); fw = lib.forward(b.h, b.l, b.c, np.array([H])); x = np.log(b.c)
        s20, s100 = np.exp(F.rv20.to_numpy(float)), np.exp(F.rv100.to_numpy(float)); m20 = x - lib.lag(x, 20)
        F["mom20"] = m20 / s100 / np.sqrt(20); F["mom100"] = (x - lib.lag(x, 100)) / s100 / 10; F["mom20_atr"] = m20 / np.exp(F.natr.to_numpy(float))
        is_ = b.t < lib.OOS; ref = is_ if is_.sum() > 500 else np.ones(b.n, bool)
        for k in ("atr_abs", "natr", "rv20", "rv100"):              # уровень инструмента вычитается: константа IS
            F[k] = F[k] - np.nanmean(F[k].to_numpy(float)[ref])
        lo, hi = lib.er_null(b); r, rv, e = fw[0, 0], fw[1, 0], fw[2, 0]
        F["trend"], F["flat"] = (e > hi) * 1., (e < lo) * 1.; F["volup"] = (rv > s100) * 1.; F["cont"] = (r * m20 > 0) * 1.; F["up"] = (r > 0) * 1.
        F["fwd"] = r / s100 / np.sqrt(H); F["inst"] = t; F["period"] = b.period; F["i"] = np.arange(b.n); F["day"] = b.t.normalize()
        F = F[np.isfinite(r) & (F.i % STEP[tf] == 0)].dropna(); out.append(F)
    d = pd.concat(out); d["t"] = d.index; return d.sort_values("t", kind="stable").reset_index(drop=True)


def fit(kind, X, y):
    if kind == "gbm":
        return lgb.LGBMClassifier(**LGB).fit(X, y)
    return make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=50_000, random_state=0), LogisticRegression(C=.05, max_iter=300)).fit(X, y)


def folds(d, k=6, embargo=10):
    """Смежные по времени блоки; из обучения вырезаны ±embargo дней вокруг теста (перекрывает горизонт цели)."""
    u = np.sort(d.day.unique()); ed = np.array_split(u, k)
    for e in ed:
        te = d.day.isin(e).to_numpy(); near = ((d.day >= e[0] - np.timedelta64(embargo * 86400, "s")) & (d.day <= e[-1] + np.timedelta64(embargo * 86400, "s"))).to_numpy()
        yield ~near, te


def auc_boot(y, P, day, B=300, seed=0):
    """AUC каждого набора и их разности с бутстрэпом блоков по 5 дней."""
    u, inv = np.unique(day, return_inverse=True); rng = np.random.default_rng(seed); ix = [np.flatnonzero(inv == k) for k in range(len(u))]
    base = {k: roc_auc_score(y, p) for k, p in P.items()}; bt = []
    for _ in range(B):
        s = (rng.integers(0, len(u), len(u) // 5 + 1)[:, None] + np.arange(5)).ravel()[:len(u)] % len(u); j = np.concatenate([ix[k] for k in s])
        bt.append([roc_auc_score(y[j], p[j]) for p in P.values()])
    bt = np.array(bt); k = list(P); a, b_ = k.index("both"), k.index("base"); df = bt[:, a] - bt[:, b_]
    return base, {q: np.quantile(bt[:, i], [.025, .975]) for i, q in enumerate(k)}, base["both"] - base["base"], np.quantile(df, [.025, .975])


def main(tf):
    d = panel(tf); core = d.inst.isin(lib.CORE).to_numpy(); per = d.period.to_numpy(); tr = core & (per == 0); rows, imp, inter, rel = [], [], [], []
    D = d[tr].reset_index(drop=True)
    for g in GOALS:
        for kind in ("logit", "gbm"):
            cv = {k: np.full(len(D), np.nan) for k in SETS}
            for a, te in folds(D):
                for k, fs in SETS.items():
                    m = fit(kind, D.loc[a, fs], D.loc[a, g]); cv[k][te] = m.predict_proba(D.loc[te, fs])[:, 1]
            M = {k: fit(kind, D[fs], D[g]) for k, fs in SETS.items()}; test = {"cv": (D, cv)}
            for nm, mk in (("oos", core & (per == 1)), ("ctrl", core & (per == 2)), ("transfer", ~core & (per >= 0))):
                z = d[mk]; test[nm] = (z, {k: M[k].predict_proba(z[fs])[:, 1] for k, fs in SETS.items()})
            for nm, (z, P) in test.items():
                y = z[g].to_numpy(); s, ci, dl, dci = auc_boot(y, P, z.day.to_numpy()); p0 = D[g].mean()
                rows.append({"tf": tf, "goal": g, "model": kind, "win": nm, "n": len(z), "rate": y.mean(), **{f"auc_{k}": v for k, v in s.items()},
                             **{f"lo_{k}": v[0] for k, v in ci.items()}, **{f"hi_{k}": v[1] for k, v in ci.items()}, "delta": dl, "dlo": dci[0], "dhi": dci[1],
                             "bss_both": 1 - brier_score_loss(y, P["both"]) / np.mean((y - p0) ** 2), "bss_base": 1 - brier_score_loss(y, P["base"]) / np.mean((y - p0) ** 2)})
                if kind == "gbm":
                    e = np.quantile(P["both"], np.arange(1, 10) / 10); q = np.searchsorted(e, P["both"])
                    rel += [(tf, g, nm, k, P["both"][q == k].mean(), y[q == k].mean(), int((q == k).sum())) for k in range(10)]
            if kind == "gbm":
                import shap
                rng = np.random.default_rng(0); m = M["both"]; X = D[SETS["both"]].iloc[rng.choice(len(D), min(6000, len(D)), replace=False)]
                ex = shap.TreeExplainer(m); sv = ex.shap_values(X); sv = sv[1] if isinstance(sv, list) else sv
                for j, f in enumerate(SETS["both"]):
                    v = X[f].to_numpy(); r = np.corrcoef(pd.Series(v).rank(), sv[:, j])[0, 1] if np.std(sv[:, j]) > 0 else 0
                    imp.append((tf, g, f, "ATR" if f in ATR else "база", float(np.abs(sv[:, j]).mean()), float(r)))
                if g in ("trend", "volup"):
                    iv = ex.shap_interaction_values(X.iloc[:400]); iv = iv[1] if isinstance(iv, list) else iv; a = np.abs(iv).mean(0); np.fill_diagonal(a, 0)
                    for u in np.argsort(-a, axis=None)[:40:2]:
                        i, j = np.unravel_index(u, a.shape); inter.append((tf, g, SETS["both"][i], SETS["both"][j], float(2 * a[i, j])))
                    if tf == "H1":
                        keep = X.iloc[:2500].reset_index(drop=True); sh = pd.DataFrame(sv[:2500], columns=SETS["both"]); top = np.abs(sh).mean().nlargest(12).index
                        pd.concat([keep[top].add_suffix("|x"), sh[top].add_suffix("|s")], axis=1).astype("float32").to_parquet(lib.RES / f"shap_points_{g}.parquet")
        print(tf, g, [(r["model"], r["win"], round(r["auc_base"], 3), round(r["auc_atr"], 3), round(r["auc_both"], 3)) for r in rows[-8:]], flush=True)
    pd.DataFrame(rows).to_csv(lib.WORK / f"ml_{tf}.csv", index=False)
    pd.DataFrame(imp, columns="tf goal feature group shap dir".split()).to_csv(lib.WORK / f"shap_{tf}.csv", index=False)
    pd.DataFrame(inter, columns="tf goal a b value".split()).to_csv(lib.WORK / f"inter_{tf}.csv", index=False)
    pd.DataFrame(rel, columns="tf goal win bin pred obs n".split()).to_csv(lib.WORK / f"rel_{tf}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
