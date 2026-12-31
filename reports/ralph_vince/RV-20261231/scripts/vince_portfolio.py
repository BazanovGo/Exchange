"""Раздел 12: портфели из шести систем. Веса подбираются до 2025 года. 1 R системы = 1% капитала при весе 1."""
from scipy import optimize
from vince_models import *

S6 = SYS
NAMES = ["Equal Weight", "Equal Risk", "Risk Parity", "Minimum Variance", "Maximum Sharpe", "Maximum Sortino", "Maximum Geometric Growth", "Ralph Vince Optimal", "Max Growth under DD 25%"]


def best(f, x0, bounds, cons=()):
    r = [optimize.minimize(f, x, method="SLSQP", bounds=bounds, constraints=cons, options=dict(maxiter=500, ftol=1e-12)) for x in x0]; return min((a for a in r if np.isfinite(a.fun)), key=lambda a: a.fun).x


def erc(C):
    w = best(lambda w: ((w * (C @ w) / (w @ C @ w) - 1 / len(w)) ** 2).sum() * 1e4, [np.full(len(C), 1 / len(C)), 1 / np.sqrt(np.diag(C)) / (1 / np.sqrt(np.diag(C))).sum()], [(1e-4, 1)] * len(C), dict(type="eq", fun=lambda w: w.sum() - 1)); return w


def dd_prob(x, qs, lim, rng, m=4000, h=252):
    y = x[block_index(len(x), m, 20, rng)[:, :h]]; out = []
    for q in qs:
        e = np.cumprod(np.maximum(1 + q * y, 0), 1); out.append((( 1 - e / np.maximum(np.maximum.accumulate(e, 1), 1)).max(1) > lim).mean())
    return np.array(out)


def weights(X, rng):
    n = X.shape[1]; one = np.full(n, 1 / n); C = np.cov(X.T); mu = X.mean(0); sd = X.std(0); eq = dict(type="eq", fun=lambda w: w.sum() - 1); b = [(0, 1)] * n; st = [one, (1 / sd) / (1 / sd).sum()] + [np.eye(n)[i] * .7 + .3 / n for i in range(n)]
    o = {"Equal Weight": one, "Equal Risk": (1 / sd) / (1 / sd).sum(), "Risk Parity": erc(C), "Minimum Variance": best(lambda w: w @ C @ w * 1e3, st, b, eq), "Maximum Sharpe": best(lambda w: -(w @ mu) / (w @ C @ w) ** .5 * 10, st, b, eq), "Maximum Sortino": best(lambda w: -(w @ mu) / np.sqrt((np.minimum(X @ w, 0) ** 2).mean()) * 10, st, b, eq)}
    q = np.array([q_opt(X[:, i]) for i in range(n)]); g = lambda v: -np.log(np.maximum(1 + X @ v, 1e-9)).mean() * 1e4
    a = best(lambda w: g(w * q), st, b, eq); o["Maximum Geometric Growth"] = a * q                       # каждая система на своём f*, веса в сумме 1
    o["Ralph Vince Optimal"] = best(g, [one * .1, q / n, q / 2], [(0, 1)] * n); k = best(lambda w: -(w @ mu) / (w @ C @ w) ** .5 * 10, st, b, eq)      # сумма весов не ограничена
    grid = np.linspace(.005, .3, 60); p = dd_prob(X @ k, grid, .25, rng); ok = grid[p <= .05]; o["Max Growth under DD 25%"] = k * min(ok.max() if len(ok) else 0, q_opt(X @ k)); return o, q


def main():
    rng = np.random.default_rng(SEED); T, F = load(); D = streams(T, F); X = pd.DataFrame({s: D[s].R for s in S6}); i = window(X.index, "IS"); V = X.to_numpy(); W, q = weights(V[i], rng); R = []; wt = []; m = {p: window(X.index, p) for p in ("IS", "OOS", "FINAL", "2025-26", "ALL")}; tgt = .15 / 252 ** .5; B = block_index(int(m["2025-26"].sum()), 4000, 20, rng); eqv = V @ W["Equal Weight"]; eqv = eqv * tgt / eqv[i].std()
    for nm, w in W.items():
        raw = V @ w; lev = tgt / raw[i].std(); y = raw * lev; own = nm in NAMES[6:]; C = np.cov(V[i].T); rc = w * (C @ w) / (w @ C @ w); wt += [dict(portfolio=nm, system=s, weight=w[j] / w.sum(), risk_per_R=w[j] if own else w[j] * lev, risk_per_R_at_vol15=w[j] * lev, risk_contribution=rc[j], return_contribution=w[j] * V[i, j].mean() / raw[i].mean()) for j, s in enumerate(S6)]; a, b = y[m["2025-26"]], eqv[m["2025-26"]]; df = [sharpe(a[k]) - sharpe(b[k]) for k in B[:1000]]
        for p, k in m.items():
            o = dict(portfolio=nm, period=p) | daily_stats(y[k]) | dict(log_growth=np.log1p(y[k]).mean() * 252); o["diversification"] = float((w * V[k].std(0)).sum() / raw[k].std())
            if own:
                z = perf(raw[k], False); o |= dict(cagr_own=z["cagr"], maxdd_own=z["maxdd"])
            if p == "2025-26":
                o |= dict(dsharpe_lo=np.percentile(df, 2.5), dsharpe_hi=np.percentile(df, 97.5))
            R.append(o)
    R = pd.DataFrame(R); R.to_csv(TAB / "22_portfolios.csv", index=False); wt = pd.DataFrame(wt); wt.to_csv(RUN / "11_Portfolio_Weights.csv", index=False, float_format="%.6g")
    E = np.cumprod(1 + Q0 * V, 0); U = 1 - E / np.maximum.accumulate(E, 0); cor = []
    for p, k in m.items():
        c = {"дневные R": np.corrcoef(V[k].T), "просадки": np.corrcoef(U[k].T), "ковариация, R²": np.cov(V[k].T)}; neg = V[k] @ np.full(6, 1 / 6) < 0; c["дни убытка портфеля"] = np.corrcoef(V[k][neg].T); nn = np.array([[np.corrcoef(*V[k][(V[k][:, a] < 0) & (V[k][:, b] < 0)][:, [a, b]].T)[0, 1] if a != b else 1 for b in range(6)] for a in range(6)]); c["оба в убытке"] = nn
        cor += [dict(period=p, kind=kk, a=S6[a], b=S6[b], value=v[a, b]) for kk, v in c.items() for a in range(6) for b in range(6)]
    pd.DataFrame(cor).to_csv(TAB / "23_correlations.csv", index=False); rc = {f"{a}|{b}": X[a].rolling(250).corr(X[b]) for ai, a in enumerate(S6) for b in S6[ai + 1:]}; pd.DataFrame(rc).to_pickle(WORK / "rolling_corr.pkl"); L = []
    for p in ("IS", "2025-26", "ALL"):
        k = m[p]; full = Q0 * V[k].mean(1); f0 = daily_stats(full); g0 = np.log1p(full).mean() * 252; L.append(dict(period=p, excluded="—", sharpe=f0["sharpe"], cagr=f0["cagr"], maxdd=f0["maxdd"], max_dd_days=f0["max_dd_days"], log_growth=g0, vol=f0["vol"]))
        for j, s in enumerate(S6):
            z = Q0 * np.delete(V[k], j, 1).mean(1); f = daily_stats(z); L.append(dict(period=p, excluded=s, sharpe=f["sharpe"], cagr=f["cagr"], maxdd=f["maxdd"], max_dd_days=f["max_dd_days"], log_growth=np.log1p(z).mean() * 252, vol=f["vol"], geo_contribution=g0 - np.log1p(full - Q0 * V[k][:, j] / 6).mean() * 252))
    L = pd.DataFrame(L); L.to_csv(TAB / "24_exclusion.csv", index=False); K = []
    for c in (0, .25, .5, .75, 1.):                                                 # сближение корреляций: худшие 10% дней каждой системы переставлены на общие даты
        Y = V.copy(); n = len(Y); h = int(.1 * n * c); g = np.random.default_rng(SEED); days = g.choice(n, h, False) if h else np.array([], int)
        for j in range(6):
            o = np.argsort(Y[:, j])[:int(.1 * n)]; pick = g.permutation(o)[:h]; pick = pick[np.argsort(Y[pick, j])]; col = Y[:, j].copy()
            keep = [a for a in pick if a not in set(days)]; free = [d for d in days if d not in set(pick)]
            col[free[:len(keep)]], col[keep[:len(free)]] = Y[keep[:len(free)], j], Y[free[:len(keep)], j]; Y[:, j] = col
        z = Q0 * Y.mean(1); f = daily_stats(z); K.append(dict(aligned_share=c, mean_corr=(np.corrcoef(Y.T).sum() - 6) / 30, sharpe=f["sharpe"], maxdd=f["maxdd"], es99=f["es99"], worst_day=z.min(), q_full=q_opt(Y.mean(1)), p_dd15_1y=dd_prob(Y.mean(1), [Q0], .15, np.random.default_rng(1))[0], p_dd25_1y=dd_prob(Y.mean(1), [Q0], .25, np.random.default_rng(1))[0]))
    K = pd.DataFrame(K); K.to_csv(TAB / "25_correlation_stress.csv", index=False)
    H = V[i] * q; mu, C = H.mean(0), np.cov(H.T); one = np.full(6, 1 / 6); fr = []                          # граница по HPR систем на собственном f*
    act = np.flatnonzero(q > 0)
    for r in np.linspace(best(lambda w: w @ C @ w * 1e3, [one], [(0, 1)] * 6, dict(type="eq", fun=lambda w: w.sum() - 1)) @ mu, mu.max(), 40):
        w = best(lambda w: w @ C @ w * 1e3, [one, np.eye(6)[mu.argmax()] * .9 + .1 / 6], [(0, 1)] * 6, [dict(type="eq", fun=lambda w: w.sum() - 1), dict(type="eq", fun=lambda w, r=r: (w @ mu - r) * 1e3)]); a, s = 1 + w @ mu, (w @ C @ w) ** .5; fr.append(dict(kind="сумма весов 1", ahpr=a, sd=s, ghpr_est=(a * a - s * s) ** .5, ghpr=np.exp(np.log(np.maximum(1 + H @ w, 1e-9)).mean()), **{x: w[j] for j, x in enumerate(S6)}))
    u = W["Ralph Vince Optimal"]
    for k in np.linspace(0, 1.8, 73):
        z = V[i] @ u * k; a, s = 1 + z.mean(), z.std(); fr.append(dict(kind="сумма весов не ограничена", ahpr=a, sd=s, ghpr_est=max(a * a - s * s, 0) ** .5, ghpr=np.exp(np.log(1 + z).mean()) if z.min() > -1 else np.nan, multiple=k, **{x: u[j] * k for j, x in enumerate(S6)}))
    pd.DataFrame(fr).to_csv(TAB / "26_frontier.csv", index=False)
    print(wt.pivot(index="portfolio", columns="system", values="weight").reindex(NAMES).round(3).to_string()); print(R[R.period.isin(["IS", "2025-26"])].pivot(index="portfolio", columns="period", values=["sharpe", "cagr", "maxdd", "maxdd_own", "cagr_own", "dsharpe_lo", "dsharpe_hi"]).reindex(NAMES).round(3).to_string()); print(L.round(3).to_string()); print(K.round(3).to_string()); print(pd.DataFrame(np.corrcoef(V.T), S6, S6).round(2).to_string())


if __name__ == "__main__":
    main()
