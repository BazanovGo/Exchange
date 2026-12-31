"""Раздел 11: режимы рынка по данным, известным до дня входа. HMM переобучается раз в год на прошлом."""
import warnings

from scipy import stats
from vince_models import *

LAB = {"trend": "Направление (цена к SMA100, ER60)", "ADX": "ADX(14)", "ER": "Коэффициент эффективности (60)", "ATR": "ATR/цена", "CHOP": "Choppiness (60)", "BBW": "Ширина Боллинджера (20)", "HURST": "Показатель Хёрста (250)", "VR": "Отношение дисперсий (5; 250)", "VOLCH": "Изменение волатильности ATR5/ATR40", "LIQ": "Объём к медиане 60 дней", "HMM": "HMM, 2 состояния"}


def hmm(r):
    from hmmlearn.hmm import GaussianHMM
    out = np.full(len(r), np.nan); y = r.index.year; x = np.column_stack([r.to_numpy() * 100, np.log(np.abs(r.to_numpy()) * 100 + .05)])
    for k in sorted(set(y)):
        tr = np.flatnonzero(y < k)
        if len(tr) < 400:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); m = GaussianHMM(2, "diag", n_iter=60, random_state=1).fit(x[tr])
        hi = m.covars_[:, 0].reshape(2, -1)[:, 0].argmax(); te = np.flatnonzero(y == k); lp = np.column_stack([stats.norm.logpdf(x, m.means_[j], np.sqrt(np.diag(m.covars_[j]) if m.covars_[j].ndim == 2 else m.covars_[j])).sum(1) for j in range(2)]); a = m.startprob_.copy()
        for t in range(te[-1] + 1):                                                # только прямой проход: сглаживания по будущему нет
            a = (a @ m.transmat_ if t else a) * np.exp(lp[t] - lp[t].max()); a /= a.sum()
            if t >= te[0]:
                out[t] = a[hi]
    return out


def features(a):
    b = pd.read_pickle(WORK / f"bars_{a}_D1.pkl"); i = b.index.tz_localize(None); h, l, c = (b["s_" + k].to_numpy(float) for k in ("high", "low", "close")); s = pd.Series(c, i); r = np.log(s).diff().fillna(0); n = 60; d = pd.DataFrame(index=i); atr = talib.ATR(h, l, c, 14)
    d["ADX"] = talib.ADX(h, l, c, 14); d["ER"] = (s - s.shift(n)).abs() / s.diff().abs().rolling(n).sum(); d["ATR"] = atr / c; tr = pd.Series(talib.TRANGE(h, l, c), i); d["CHOP"] = np.log(tr.rolling(n).sum() / (pd.Series(h, i).rolling(n).max() - pd.Series(l, i).rolling(n).min())) / np.log(n); d["BBW"] = 4 * s.rolling(20).std() / s.rolling(20).mean()
    d["VR"] = r.rolling(5).sum().rolling(250).var() / (5 * r.rolling(250).var()); lg = np.array([2, 5, 10, 20, 40]); lp = np.log(s); sd = np.column_stack([np.log((lp - lp.shift(k)).rolling(250).std()) for k in lg]); z = np.log(lg) - np.log(lg).mean(); d["HURST"] = (sd * z).sum(1) / (z ** 2).sum(); d["VOLCH"] = talib.ATR(h, l, c, 5) / talib.ATR(h, l, c, 40); v = b.volume.set_axis(i); d["LIQ"] = v / v.rolling(60).median(); d["HMM"] = hmm(r)
    q = pd.DataFrame(index=i)
    for k in d:
        if k == "HMM":
            q[k] = np.where(d[k].isna(), None, np.where(d[k] > .5, "высокая волатильность", "низкая волатильность")); continue
        lo, hi = d[k].rolling(500, min_periods=120).quantile(1 / 3), d[k].rolling(500, min_periods=120).quantile(2 / 3); q[k] = np.where(lo.isna() | d[k].isna(), None, np.where(d[k] > hi, "верхняя треть", np.where(d[k] < lo, "нижняя треть", "средняя треть")))
    m = s.rolling(100).mean(); er = q["ER"]; q["trend"] = np.where(m.isna() | pd.isna(er), None, np.where(er == "нижняя треть", "боковик", np.where(s > m, "тренд вверх", "тренд вниз"))); return a, q.shift()   # вход использует только прошлый день


def block(R, wt=None):
    w = R[R > 0]; l = R[R <= 0]; f = opt_f(R) if len(l) else np.nan; q = min(f / -R.min(), .02) if len(l) else 0
    e = np.cumprod(np.maximum(1 + .01 * R, 0)); return dict(trades=len(R), expectancy_R=R.mean(), profit_factor=w.sum() / -l.sum() if len(l) else np.nan, win_rate=(R > 0).mean(), payoff=w.mean() / -l.mean() if len(w) and len(l) else np.nan, f_opt=f, q_full=f / -R.min() if len(l) else np.nan, maxdd_1pct=dd(np.r_[1, e]).max(), geo_growth_per_100=np.log(e[-1]) / len(R) * 100)


def main():
    T, F = load()
    with ProcessPoolExecutor(3) as e:
        Q = dict(e.map(features, CORE))
    T["day"] = T.entry.dt.normalize(); G = []
    for a, g in T.groupby("asset"):
        G.append(g.join(Q[a][list(LAB)], on="day"))
    T = pd.concat(G).sort_values("exit"); T.to_pickle(WORK / "trades_regime.pkl"); rows, tests, dyn = [], [], []
    for s in OBJ:
        d0 = T if s == "PORT" else T[T.system == s]
        for k in LAB:
            for per in ("IS", "2025-26", "ALL"):
                d = d0[window(d0.entry, per) & d0[k].notna()]
                for v, g in d.groupby(k):
                    if len(g) >= 15:
                        rows.append(dict(object=s, indicator=LAB[k], key=k, state=v, period=per) | block(g.R.to_numpy()))
            A, B = ("тренд вверх", "боковик") if k == "trend" else ("высокая волатильность", "низкая волатильность") if k == "HMM" else ("верхняя треть", "нижняя треть"); r = dict(object=s, key=k)
            for per in ("IS", "2025-26"):
                d = d0[window(d0.entry, per)]; x, y = d.R[d[k] == A], d.R[d[k] == B]
                if min(len(x), len(y)) > 15:
                    t, p = stats.ttest_ind(x, y, equal_var=False); r |= {f"diff_{per}": x.mean() - y.mean(), f"p_{per}": p}
            tests.append(r)
            if s != "PORT":                                                         # размер 1,5 в лучшем состоянии и 0,5 в худшем; порядок выучен до 2025 года
                m = d0[window(d0.entry, "IS")].groupby(k).R.agg(["mean", "size"]); m = m[m["size"] >= 30]
                if len(m) >= 2:
                    w = d0[k].map({m["mean"].idxmax(): 1.5, m["mean"].idxmin(): .5}).fillna(1.).astype(float); z = dict(system=s, key=k, best=m["mean"].idxmax(), worst=m["mean"].idxmin())
                    for per in ("IS", "2025-26"):
                        i = window(d0.entry, per); y, x = (w * d0.R)[i], d0.R[i]; z |= {f"base_{per}": x.mean() / x.std(), f"rule_{per}": y.mean() / y.std(), f"expectancy_base_{per}": x.mean(), f"expectancy_per_size_{per}": y.sum() / w[i].sum()}
                    dyn.append(z)
    r = pd.DataFrame(rows); r.to_csv(TAB / "20_regimes.csv", index=False); t = pd.DataFrame(tests); ok = t["p_IS"].notna(); t.loc[ok, "holm_IS"], t.loc[ok, "bh_IS"] = holm(t.p_IS[ok]), bh(t.p_IS[ok]); t.to_csv(TAB / "20_regime_tests.csv", index=False); y = pd.DataFrame(dyn); y.to_csv(TAB / "21_regime_sizing.csv", index=False)
    print(r[(r.key.isin(["trend", "ATR", "ER", "LIQ", "VOLCH"])) & (r.period != "ALL")].pivot_table(index=["key", "state", "period"], columns="object", values="expectancy_R").round(3).to_string()); print(t.sort_values("p_IS").head(12).round(4).to_string()); y["gain_is"], y["gain_oos"] = y["rule_IS"] / y["base_IS"] - 1, y["rule_2025-26"] - y["base_2025-26"]; print("правило режима улучшило IS / 2025–26:", (y["rule_IS"] > y["base_IS"]).mean(), (y.gain_oos > 0).mean())
    print(y.sort_values("gain_is", ascending=False).groupby("system").head(1).round(3).to_string())


if __name__ == "__main__":
    main()
