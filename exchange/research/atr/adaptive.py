"""Адаптивная модель режимов: ежегодное переобучение на прошлом, вероятности тренда и флета, переключение логики.

Для года Y модель обучена на барах до 1 января Y минус очистка; инструменты CORE вместе. Прогноз — режим следующих
20 баров по ER (в определении режима ATR нет). Переключатель сравнивается не только с постоянной стратегией, но и со
случайным: ряд вероятностей циклически сдвигается во времени — доля разрешённых входов та же, информация уничтожена."""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

import lib
import ml
import strat
import strat_analyze as sa

warnings.simplefilter("ignore")
YEARS = range(2018, 2027)
TREND = {"don": 50, "mode": "atr", "sl": strat.INF, "tp": strat.INF, "trail": 6}           # центр сетки, не победитель
REV = {"sma": 50, "k": 3, "stop": 4, "filt": "none"}


def predict(tf, fs):
    """Причинные вероятности P(trend), P(flat), P(volup) на каждом баре с 2018 года."""
    ml.STEP[tf] = 1; d = ml.panel(tf); core = d.inst.isin(lib.CORE).to_numpy(); yr = d.t.dt.year.to_numpy(); out = d[["inst", "t", "i", "day", "trend", "flat", "volup"]].copy()
    for g in ("trend", "flat", "volup"):
        p = np.full(len(d), np.nan); b0 = np.full(len(d), np.nan)
        for y in YEARS:
            tr = core & (d.t < pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=10 if tf != "D1" else 40)).to_numpy() & (d.i.to_numpy() % (4 if tf == "H1" else 1) == 0); te = yr == y
            m = make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0), LogisticRegression(C=.05, max_iter=300)).fit(d.loc[tr, fs], d.loc[tr, g])
            p[te] = m.predict_proba(d.loc[te, fs])[:, 1]; b0[te] = d.loc[tr, g].mean()
        out[f"p_{g}"] = p; out[f"b_{g}"] = b0
    return out[out.p_trend.notna()]


def backtest(tf, Q, mode, shift=0.0):
    """Месячный результат портфеля CORE; mode: always / rev / model / atr (порог перцентиля ATR вместо модели)."""
    X = []
    for t in lib.CORE:
        b = lib.load(t, tf); cx = CX[t]; q = Q[Q.inst == t]; pt = np.full(b.n, np.nan); pf = pt.copy(); pt[q.i], pf[q.i] = q.p_trend, q.p_flat
        if shift:
            k = int(len(q) * shift); pt[q.i], pf[q.i] = np.roll(q.p_trend, k), np.roll(q.p_flat, k)
        A = np.zeros((2, 4, len(cx.months))); base = strat.build(cx, "exits", TREND); rev = strat.build(cx, "meanrev", REV); live = np.isfinite(pt)
        med = pd.Series(pt).expanding(200).median().shift(1).to_numpy(); hi = pd.Series(pf).expanding(200).quantile(.8).shift(1).to_numpy()
        gt = {"always": live, "rev": ~live & False, "model": live & (pt > med), "atr": live & (cx.pct(14, 250) > 50), "both": live & (pt > med)}[mode]
        gr = {"rev": live, "both": live & (pf > hi)}.get(mode, live & False)
        for (sig, xl, xs, a, sl, tp, tr, tm, w), g in ((base, gt), (rev, gr)):
            if g.any():
                s = np.where(g, sig, 0).astype(np.int8)
                A += strat.simulate(b.o, b.h, b.l, b.c, b.roll, cx.tb, cx.mon, len(cx.months), s, np.asarray(xl, bool), np.asarray(xs, bool), np.nan_to_num(a), float(sl), float(tp), float(tr), int(tm), np.asarray(w, float), True)[0]
        z = sa.align(A[None], cx.months.astype(str))[0, 2]; X.append(sa.net(z) / SG[t] * .03)
    x = np.nanmean(np.stack(X), 0); x[: sa.MONTHS.get_loc(pd.Period("2018-01"))] = np.nan; return x


if __name__ == "__main__":
    SG = {t: sa.sigma(t) for t in lib.INST}; met, bt, cal, series = [], [], [], {}
    for tf in ("H1", "H4", "D1"):
        for nm, fs in (("base", ml.BASE), ("atr", ml.ATR), ("both", ml.BASE + ml.ATR)):
            Q = predict(tf, fs)
            for g in ("trend", "flat", "volup"):
                for y, z in list(Q[Q.inst.isin(lib.CORE)].groupby(Q.t.dt.year)) + [("all", Q[Q.inst.isin(lib.CORE)]), ("transfer", Q[Q.inst.isin(lib.TRANSFER)])]:
                    met.append({"tf": tf, "set": nm, "goal": g, "year": y, "n": len(z), "rate": z[g].mean(), "auc": roc_auc_score(z[g], z[f"p_{g}"]), "bss": 1 - brier_score_loss(z[g], z[f"p_{g}"]) / brier_score_loss(z[g], z[f"b_{g}"])})
                z = Q[Q.inst.isin(lib.CORE)]; k = pd.qcut(z[f"p_{g}"], 10, labels=False, duplicates="drop")
                if nm == "both":
                    cal += [{"tf": tf, "goal": g, "bin": int(i), "pred": w[f"p_{g}"].mean(), "obs": w[g].mean(), "n": len(w)} for i, w in z.groupby(k)]
        CX = {t: strat.Ctx(lib.load(t, tf)) for t in lib.CORE}; rng = np.random.default_rng(0)
        for mode in ("always", "rev", "atr", "model", "both"):
            x = backtest(tf, Q, mode); series[f"{tf}|{mode}"] = x; r = {"tf": tf, "mode": mode, "sr_pre": float(sa.sharpe(x[:sa.O0])), "sr_post": float(sa.sharpe(x[sa.O0:])), "sr_all": float(sa.sharpe(x)), "ret_all": float(np.nansum(x) * 100)}
            if mode in ("model", "both"):
                nu = np.array([float(sa.sharpe(backtest(tf, Q, mode, s))) for s in rng.uniform(.05, .95, 100)]); r.update(null_mean=nu.mean(), null_sd=nu.std(ddof=1), p_gate=float((np.sum(nu >= r["sr_all"]) + 1) / 101))
            bt.append(r); print(r, flush=True)
    pd.DataFrame(met).to_csv(lib.RES / "adaptive_metrics.csv", index=False); pd.DataFrame(bt).to_csv(lib.RES / "adaptive_backtest.csv", index=False)
    pd.DataFrame(cal).to_csv(lib.RES / "adaptive_calibration.csv", index=False); pd.DataFrame(series, index=sa.MONTHS.astype(str)).to_parquet(lib.RES / "adaptive_series.parquet")
    m = pd.DataFrame(met); print(m[m.year.isin(["all", "transfer"])].round(3).to_string())
