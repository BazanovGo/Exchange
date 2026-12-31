"""Раздел 6: optimal f всеми способами, сетка 0…1 шагом 0,001, динамическое f, цена ошибки, 15 моделей размера."""
from vince_models import *

GRID_F = np.round(np.arange(0, 1.0005, .001), 3)


def one(a):
    """Все оценки f по одному ряду."""
    nm, unit, per, x, days, seed = a; rng = np.random.default_rng(seed); n = len(x); L = -x.min(); f = opt_f(x); g = float(growth(x / L, f)[0]) if f > 0 else 0.0; p = (x > 0).mean(); B = x[x > 0].mean() / -x[x <= 0].mean()
    o = dict(object=nm, unit=unit, period=per, n=n, worst_R=-L, mean_R=x.mean(), f_opt=f, q_full=f / L, geo_mean=1 + g, geo_mean_per_year=(1 + g) ** (n / days * 252) - 1, twr=(1 + g) ** n if n * np.log1p(g) < 700 else np.inf)
    o["ahpr"], o["sd_hpr"] = 1 + f * x.mean() / L, f * x.std() / L; o["geo_mean_est"] = max(o["ahpr"] ** 2 - o["sd_hpr"] ** 2, 0) ** .5; o["gat_R"] = g * L / f if f else 0; o["threshold_R"] = x.mean() / o["gat_R"] * L / f if f else np.nan          # порог геометрической торговли (2.02), капитал в R
    o["capital_per_R"] = L / f if f else np.nan; o["kelly_formula"] = max(((B + 1) * p - 1) / B, 0); o["kelly_q"] = max(x.mean() / (x ** 2).mean(), 0)
    fn, Ln = normal_f(x); o["f_normal"], o["q_normal"] = fn, fn / Ln if Ln > 0 else 0; q, d, pv = fit_char(x); fc, Lc = char_f(x, q); o |= dict(zip(("ch_loc", "ch_scale", "ch_skew", "ch_kurt"), q)); o["ks_D"], o["ks_p"] = d, pv; o["f_char"], o["q_char"] = fc, fc / Lc if Lc > 0 else 0; z = (x - x.mean()) / x.std(); k = stats.kstest(z, "norm"); o["ks_normal_D"], o["ks_normal_p"] = k.statistic, k.pvalue
    fb, Lb = binned_f(x); o["f_binned"], o["q_binned"] = fb, fb / Lb if Lb > 0 else 0
    for lab, sh, st in (("shrink50", .5, 1), ("stretch150", 1, 1.5)):
        v, w = normal_f(x, shrink=sh, stretch=st); o["q_normal_" + lab] = v / w if w > 0 else 0
    b = [opt_f(y) / max(-y.min(), 1e-9) for y in (x[block_index(n, 1, 10, rng)[0]] for _ in range(400))]; o["q_lo"], o["q_hi"] = np.percentile(b, [2.5, 97.5]); o["share_no_f"] = np.mean(np.array(b) <= 0)
    gg = growth(x / L, GRID_F); lt = np.log1p(np.where(gg > -1, gg, np.nan)) * n; mdd = np.array([dd(np.cumprod(np.r_[1, np.maximum(1 + v * x / L, 0)])).max() for v in GRID_F]) if unit != "сделка по рынку" else np.full(len(GRID_F), np.nan)
    return o, pd.DataFrame(dict(object=nm, unit=unit, period=per, f=GRID_F, q_per_R=GRID_F / L, G=np.where(gg > -1, gg, np.nan), log_TWR=lt, log10_TWR=lt / np.log(10), maxdd=mdd))


def dynamic(a):
    """f только по прошлым сделкам. Размер действует на следующую сделку."""
    s, x, dates = a; out = []; roll = []; W = [30, 50, 100, 200, 300, 500, 0]; st = 500 if len(x) > 1000 else 100; stat = q_opt(x[:st])
    for w in W:
        if len(x) - max(st, w) < 50:                                                    # окно длиннее истории
            continue
        q = np.full(len(x), np.nan)
        for i in range(max(w, 30), len(x)):
            y = x[max(0, i - w):i] if w else x[:i]; q[i] = opt_f(y) / -y.min() if y.min() < 0 and y.mean() > 0 else 0.0
        v = np.arange(len(x)) >= max(st, w)
        for k in (.25, 1.0):
            r = 1 + k * q[v] * x[v]; e = np.cumprod(np.maximum(r, 0)); out.append(dict(system=s, window=w or "расширяющееся", share_of_f=k, trades=int(v.sum()), mean_log_growth=np.log(np.maximum(r, 1e-12)).mean(), ruined=bool((r <= 0).any()), maxdd=dd(np.r_[1, e]).max(), q_median=np.median(q[v]), q_p10=np.percentile(q[v], 10), q_p90=np.percentile(q[v], 90), share_zero=(q[v] == 0).mean()))
        roll.append(pd.DataFrame(dict(system=s, window=w, trade=np.arange(len(x)), date=dates, q=q)).iloc[:: max(len(x) // 800, 1)])
    v = np.arange(len(x)) >= st
    for k in (.25, 1.):
        r = 1 + k * stat * x[v]; out.append(dict(system=s, window=f"постоянное по первым {st}", share_of_f=k, trades=int(v.sum()), mean_log_growth=np.log(np.maximum(r, 1e-12)).mean(), ruined=bool((r <= 0).any()), maxdd=dd(np.r_[1, np.cumprod(np.maximum(r, 0))]).max(), q_median=stat))
    return out, pd.concat(roll)


def main():
    T, F = load(); D = streams(T, F); J = []; TS = trade_streams(T)
    for s in OBJ:
        for per in ("IS", "2025-26", "ALL"):
            m = window(D[s].index, per); J.append((s, "день", per, D[s].R[m].to_numpy(), m.sum(), 1)); w = window(TS[s].entry, per); J.append((s, "сделка", per, TS[s].R[w].to_numpy(), m.sum(), 2))
    for s in SYS:
        for a in CORE:
            for per in ("IS", "ALL"):
                x = T[(T.system == s) & (T.asset == a) & window(T.entry, per)].R.to_numpy()
                if len(x) >= 20 and x.min() < 0 < x.max():
                    J.append((s + "|" + a, "сделка по рынку", per, x, int(window(D[s].index, per).sum()), 3))
    with ProcessPoolExecutor(4) as e:
        A = list(e.map(one, J)); Y = list(e.map(dynamic, [(s, TS[s].R.to_numpy(), TS[s].exit.to_numpy()) for s in SYS]))
    f = pd.DataFrame([a[0] for a in A]); f.to_csv(TAB / "06_optimal_f.csv", index=False); g = pd.concat([a[1] for a in A if a[0]["unit"] != "сделка по рынку"]); g.to_csv(RUN / "08_Optimal_F.csv", index=False, float_format="%.6g")
    pd.DataFrame([x for y in Y for x in y[0]]).to_csv(TAB / "07_dynamic_f.csv", index=False); pd.concat([y[1] for y in Y]).to_pickle(WORK / "rolling_f.pkl"); C, M = [], []
    for s in OBJ:
        x = D[s].R.to_numpy(); fit = window(D[s].index, "IS"); q = q_opt(x[fit]); r, qs = returns(D[s], fit)
        for per in ("IS", "OOS", "FINAL", "2025-26", "ALL"):
            m = window(D[s].index, per)
            for k in (0, .1, .25, .5, .75, .9, 1, 1.1, 1.25, 1.5, 2, 3):
                h = 1 + k * q * x[m]; C.append(dict(object=s, period=per, multiple_of_f=k, log_growth_per_year=np.log(h).mean() * 252 if h.min() > 0 else -np.inf, maxdd=dd(np.cumprod(np.r_[1, np.maximum(h, 0)])).max()))
            for j, nm in enumerate(MODELS):
                M.append(dict(object=s, period=per, model=nm, risk_per_R=qs[j]) | perf(r[m, j], ADD[j]))
    pd.DataFrame(C).to_csv(TAB / "08_cost_of_f_error.csv", index=False); M = pd.DataFrame(M); M.to_csv(TAB / "09_sizing_models.csv", index=False)
    print(f[f.unit != "сделка по рынку"][["object", "unit", "period", "worst_R", "f_opt", "q_full", "q_lo", "q_hi", "share_no_f", "geo_mean_per_year", "kelly_formula", "kelly_q", "q_normal", "q_char", "q_binned", "ks_p", "ks_normal_p", "threshold_R", "capital_per_R"]].round(4).to_string())
    print(M[M.object.isin(["PORT", "SAR_H4", "SMA_H4"]) & M.period.isin(["IS", "2025-26"])].pivot(index="model", columns=["object", "period"], values=["cagr", "maxdd"]).reindex(MODELS).round(3).to_string())
    print(pd.read_csv(TAB / "07_dynamic_f.csv").pivot_table(index=["window", "share_of_f"], columns="system", values="mean_log_growth").round(4).to_string())


if __name__ == "__main__":
    main()
