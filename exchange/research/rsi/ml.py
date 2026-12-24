"""Потеря информации при нормализации, многомерные состояния, память и предельная прогностическая способность.

На одной выборке сравниваются наборы признаков (раздел 30 и 35 ТЗ). Цели через h баров от следующего открытия: up — рост; big — |ход| >
медианы (в ATR·√h); vol — σ выше σ100; trend — |ER| выше 70-го перцентиля IS; cont — продолжение 14-барного хода.
Обучение — IS CORE; проверка — очищенная блочная CV, OOS, CTRL, перенос на TTF и COFFEE."""
import os
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

import causal
import feats
from osc import RES, WORK, lib, parts

warnings.simplefilter("ignore"); np.seterr(all="ignore")
STEP = {"M10": 10, "H1": 3, "D1": 1}; HZ = {"M10": 20, "H1": 20, "D1": 10}
LGB = dict(objective="binary", learning_rate=.03, num_leaves=15, min_child_samples=300, subsample=.7, subsample_freq=1, colsample_bytree=.6, reg_lambda=10.0, n_estimators=200, verbose=-1, random_state=0)
G = lambda g: [k for k, v in feats.NAME.items() if v[1] == g]
SETS = {"RSI": ["rsi14"], "ln RS": ["lrs"], "AG и AL": ["ag", "al"], "RSI + сумма": ["rsi14", "inten"], "RSI + частота роста": ["rsi14", "freq"], "RSI + частота падений": ["rsi14", "fdn"], "RSI + волатильность": ["rsi14", "rv20"], "RSI + эффективность": ["rsi14", "er20"],
        "все компоненты": ["rsi14", "ag", "al", "inten", "freq", "fdn", "amp", "vg", "vl", "jump", "rv20", "er20"], "динамика RSI": ["rsi14"] + G("динамика"), "время и фазы": ["rsi14"] + G("время") + G("жизненный цикл"), "несколько RSI": G("несколько RSI") + [k for k in G("положение") if k.startswith("rsi")],
        "дивергенции": ["rsi14"] + G("дивергенции"), "старший ТФ": ["rsi14"] + G("межтаймфреймовые"), "память: 20 прошлых RSI": [f"lag{k}" for k in (0, 1, 2, 3, 5, 8, 12, 20)], "вся RSI-модель": [k for k in feats.NAME if feats.NAME[k][1] != "контроль"], "только цена": G("контроль"), "RSI-модель + цена": list(feats.NAME)}


def panel(tf, insts=lib.INST, r=None):
    h = HZ[tf]; out = []
    for t in insts:
        b = causal.bars(t, tf, r); f, a = feats.features(b); per = causal.period(b); g, l = parts(b, 14); f["ag"], f["al"], f["lrs"] = np.log(g / b.c + 1e-7), np.log(l / b.c + 1e-7), np.log((g + 1e-12) / (l + 1e-12)); x = np.log(b.c); d = np.diff(x, prepend=x[0])
        f["fdn"] = lib.r_mean_std((d < 0).astype(float), 14)[0]
        for k in (0, 1, 2, 3, 5, 8, 12, 20):
            f[f"lag{k}"] = lib.lag(f["rsi14"], k)
        o = causal.outcome(np.log(b.o), np.array([h])); F = pd.DataFrame(f); is_ = np.asarray(b.t < lib.OOS); ref = is_ if is_.sum() > 500 else np.ones(b.n, bool)
        for k in ("ag", "al", "inten", "rv20"):
            F[k] -= np.nanmean(F[k].to_numpy()[ref])
        z = o[0, 0] / (a / b.c) / h ** .5; s = lib.r_mean_std(d, 100)[1]; F["z"] = np.clip(z, -8, 8); F["ret"] = o[0, 0]; F["up"] = z > 0; F["big"] = np.abs(z) > np.nanmedian(np.abs(z[ref])); F["vol"] = o[1, 0] > s; F["cont"] = z * np.sign(x - lib.lag(x, 14)) > 0
        F["trend"] = o[2, 0] > np.nanquantile(o[2, 0][ref], .7); F["inst"] = t; F["per"] = per; F["t"] = b.t; F["i"] = np.arange(b.n); out.append(F[(F.i % STEP[tf] == 0) & np.isfinite(z) & (per >= 0)].dropna(subset=["rsi224", "htf"] if tf != "D1" else ["rsi224"]))
    return pd.concat(out).sort_values("t", kind="stable").reset_index(drop=True)


def boot(y, p, q, day, B=200):
    """95% интервал AUC и разности с базой: блоки по 5 дней."""
    u, inv = np.unique(day, return_inverse=True); ix = [np.flatnonzero(inv == k) for k in range(len(u))]; rng = np.random.default_rng(0); r = []
    for _ in range(B):
        j = np.concatenate([ix[k] for k in ((rng.integers(0, len(u), len(u) // 5 + 1)[:, None] + np.arange(5)).ravel()[:len(u)] % len(u))]); a = roc_auc_score(y[j], p[j]); r.append((a, a - roc_auc_score(y[j], q[j])))
    return np.quantile(r, (.025, .975), axis=0)


def main(tf, nj, r=None):
    d = panel(tf, lib.INST if r is None else lib.CORE, r); core = d.inst.isin(lib.CORE).to_numpy(); per = d.per.to_numpy(); tr = core & (per == 0); day = d.t.dt.normalize().to_numpy(); rows = []; D = d[tr]; dd = day[tr]; u = np.unique(dd)
    fold = [(~((dd >= e[0] - np.timedelta64(15, "D")) & (dd <= e[-1] + np.timedelta64(15, "D"))), np.isin(dd, e)) for e in np.array_split(u, 5)]
    for goal in ("up", "cont", "big", "vol", "trend"):
        y = d[goal].to_numpy(int); keep = {}
        for nm, cols in SETS.items():
            cols = [c for c in cols if c in d and d[c].notna().any()]; X = d[cols].astype(np.float32); cv = np.full(tr.sum(), np.nan)
            for a, e in fold:
                cv[e] = lgb.LGBMClassifier(**LGB, n_jobs=nj).fit(X[tr][a], y[tr][a]).predict_proba(X[tr][e])[:, 1]
            m = lgb.LGBMClassifier(**LGB, n_jobs=nj).fit(X[tr], y[tr]); keep[nm] = {"cv": (y[tr], cv, dd)}
            for w, k in (("oos", core & (per == 1)), ("ctrl", core & (per == 2)), ("transfer", ~core)):
                if k.sum() > 100:
                    keep[nm][w] = (y[k], m.predict_proba(X[k])[:, 1], day[k])
            for w, (yy, p, dy) in keep[nm].items():
                q = keep["RSI"][w][1]; (lo, dl), (hi, dh) = boot(yy, p, q, dy); base = y[tr].mean()
                rows.append(dict(tf=tf, goal=goal, set=nm, win=w, n=len(yy), auc=roc_auc_score(yy, p), lo=lo, hi=hi, d_rsi=roc_auc_score(yy, p) - roc_auc_score(yy, q), dlo=dl, dhi=dh, brier_skill=1 - brier_score_loss(yy, p) / brier_score_loss(yy, np.full(len(yy), base)), logloss=log_loss(yy, np.clip(p, 1e-6, 1 - 1e-6))))
        print(tf, goal, flush=True); pd.DataFrame(rows).to_csv(WORK / f"ml_{tf}{'' if r is None else f'_m{r}'}.csv", index=False)


def shap(tf, nj):
    """TreeSHAP (точный, встроенный в LightGBM): средний |вклад| каждого признака всей RSI-модели на 2025–2026, доли по группам."""
    d = panel(tf, lib.CORE); tr, te = (d.per == 0).to_numpy(), (d.per > 0).to_numpy(); cols = [c for c in feats.NAME if c in d and d[c].notna().any()]; X = d[cols].astype(np.float32); rows = []
    for goal in ("up", "vol"):
        m = lgb.LGBMClassifier(**LGB, n_jobs=nj).fit(X[tr], d[goal][tr].astype(int)); v = np.abs(m.predict_proba(X[te], pred_contrib=True)[:, :-1]).mean(0)
        rows += [dict(tf=tf, goal=goal, feature=c, name=feats.NAME[c][0], group=feats.NAME[c][1], share=x) for c, x in zip(cols, v / v.sum())]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        x = pd.concat(pd.read_csv(WORK / f"ml_{t}.csv") for t in ("M10", "H1", "D1")); x.to_csv(RES / "ml_sets.csv", index=False, float_format="%.5g"); print(x.pivot_table(index=["tf", "set"], columns=["goal", "win"], values="auc", sort=False).round(3).to_string())
    elif sys.argv[1] == "shap":
        x = pd.concat(shap(t, int(os.environ.get("NPROC", 2))) for t in ("M10", "H1", "D1")); x.to_csv(RES / "shap.csv", index=False, float_format="%.4g"); print(x.pivot_table(index="group", columns=["goal", "tf"], values="share", aggfunc="sum").round(3).to_string()); print(x.sort_values("share", ascending=False).groupby(["goal", "tf"]).head(6).to_string())
    else:
        for t in sys.argv[1].split(","):
            main(t, int(os.environ.get("NPROC", 2)))
