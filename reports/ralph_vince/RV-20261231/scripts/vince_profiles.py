"""Раздел 13: три профиля риска. Доля капитала на 1 R выбирается по данным до 2025 года, проверка — 2025 и 2026 годы."""
from numba import set_num_threads
from vince_mc import collect, paths, setup, states, wilson
from vince_models import *

CHECK = ["bootstrap", "block", "stationary", "parametric", "regime"]
MID = dict(bootstrap=1, block=2, stationary=3, parametric=4, regime=5, extreme=6)


def candidates(D):
    X = pd.DataFrame({s: D[s].R for s in SYS}); w = pd.read_csv(RUN / "11_Portfolio_Weights.csv").pivot(index="portfolio", columns="system", values="weight")[SYS]
    o = {s: X[s] for s in SYS}
    for nm in ("Equal Weight", "Equal Risk", "Risk Parity", "Maximum Sharpe", "Maximum Geometric Growth"):
        o[nm] = X @ w.loc[nm].to_numpy()
    e = o["Equal Weight"]; o["Equal Weight + цель по волатильности"] = e * pd.Series(scale_vol(e.to_numpy(), 1.), e.index) * e[e.index < OOS].std(); return o


def mc(x, st, Q, H, N, method):
    X = np.outer(x, Q); add = np.zeros(len(Q), bool); k, _ = setup(X, np.asarray(Q, float), st, x, 20, 504)
    return paths(X, add, k["sizes"], k["sgn"], np.array(H), N, MID[method], 20, SEED + 77 * MID[method], k["mu"], k["sd"], k["ztab"], st, k["P"], k["lists"], k["lens"], k["pe"], k["shock"])


def main():
    set_num_threads(3); T, F = load(); D = streams(T, F); C = candidates(D); idx = D["PORT"].index; st = states(idx, F); i = window(idx, "IS"); P = CFG["profiles"]; rows, final, surf = [], [], []
    for nm, s in C.items():
        x = s.to_numpy(); tr = x[i]; qf = q_opt(tr); Q = qf * np.r_[np.arange(.01, .2, .01), np.arange(.2, 1.01, .04)]; pr = {}
        for me in CHECK:
            _, d, lo, _, _ = mc(tr, st[i], Q, [252], 20000, me); pr[me] = d[0]
            for j, q in enumerate(Q):
                surf.append(dict(candidate=nm, method=me, f_share=q / qf, risk_per_R=q, **{f"dd{int(l * 100)}": (d[0, j] > l).mean() for l in (.1, .15, .2, .25, .3, .4, .5, .7)}, p_half=(lo[0, j] <= .5).mean()))
        for prof, (lim, a) in P.items():
            p = np.max([(v > lim).mean(1) for v in pr.values()], 0); ok = np.flatnonzero(p <= a)
            if not len(ok):
                rows.append(dict(profile=prof, candidate=nm, limit=lim, solution=False)); continue
            j = ok.max(); q = Q[j] if j == len(Q) - 1 else np.interp(a, p[j:j + 2], Q[j:j + 2]); q = min(q, qf); g = np.log1p(q * tr).mean() * 252; o = dict(profile=prof, candidate=nm, limit=lim, solution=True, risk_per_R=q, f_share=q / qf, log_growth_is=g, p_limit=float(np.interp(q, Q, p)))
            for per in ("OOS", "FINAL", "2025-26", "ALL"):
                m = window(idx, per); z = perf(q * x[m], False); o |= {f"cagr_{per}": z["cagr"], f"maxdd_{per}": z["maxdd"], f"log_growth_{per}": np.log1p(q * x[m]).mean() * 252}
            rows.append(o)
    r = pd.DataFrame(rows); r.to_csv(TAB / "27_profile_candidates.csv", index=False); pd.DataFrame(surf).to_csv(TAB / "28_dd_surface.csv", index=False); H = [252, 756, 1260, 2520]; seen = {}
    pick = r[r.solution].sort_values("log_growth_is", ascending=False).groupby("profile").head(1).assign(rule="лучший рост до 2025"); eq = r[(r.candidate == "Equal Weight") & r.solution].assign(rule="равные доли"); pick = pd.concat([pick, eq])
    for t in pick.itertuples():
        x = C[t.candidate].to_numpy(); q = t.risk_per_R
        for src, y, s in (("до 2025", x[i], st[i]), ("2015–2026", x, st), ("2015–2026, преимущество вдвое меньше", x - x.mean() / 2, st), ("2025–2026", x[~i], st[~i])):
            R = {me: mc(y, s, [q], H, 100000, me) for me in (CHECK + ["extreme"] if src != "2025–2026" else ["stationary", "bootstrap"])}; n = len(y)
            for h, hz in enumerate(("1 г.", "3 г.", "5 л.", "10 л.")):
                for me, (e, d, lo, u, sk) in R.items():
                    e, d, lo, u = e[h, 0], d[h, 0], lo[h, 0], u[h, 0]; yr = H[h] / 252; cg = np.maximum(e, 1e-12) ** (1 / yr) - 1; k = int((d > t.limit).sum()); kk = int((lo <= .5).sum()); a = wilson(k, len(d)); b = wilson(kk, len(d)); g = np.log1p(q * y).mean() * 252
                    final.append(dict(profile=t.profile, rule=t.rule, candidate=t.candidate, source=src, method=me, horizon=hz, risk_per_R=q, f_share=t.f_share, cagr_mean=cg.mean(dtype=float), cagr_median=np.median(cg), dd_mean=d.mean(dtype=float), dd95=np.percentile(d, 95), dd99=np.percentile(d, 99), p_limit=k / len(d), p_limit_lo=a[0], p_limit_hi=a[1], p_half=kk / len(d), p_half_lo=b[0], p_half_hi=b[1], p_loss=(e < 1).mean(), underwater_p50=np.percentile(u, 50), underwater_p95=np.percentile(u, 95), loss_days_p95=np.percentile(sk[h], 95), log_growth=g, years_to_double=np.log(2) / g if g > 0 else np.nan, recovery_years_from_dd95=-np.log(1 - np.percentile(d, 95)) / g if g > 0 else np.nan))
    f = pd.DataFrame(final); f.to_csv(TAB / "29_profiles.csv", index=False)
    x = D["PORT"].R.to_numpy(); q = q_opt(x[i]); A = []                       # глава 8: активная доля на полном f и статическая доля f
    for fr in (.05, .1, .2, .3):
        g, G = np.log1p(fr * q * x[i]).mean(), np.log1p(q * x[i]).mean(); n = np.arange(1, 5000); w = np.flatnonzero(fr * np.exp(G * n) + 1 - fr >= np.exp(g * n))
        for per in ("IS", "2025-26", "ALL"):
            y = x[window(idx, per)]; act = np.cumprod(np.maximum(1 + q * y, 0)); e1 = fr * act + 1 - fr; e2 = np.cumprod(1 + fr * q * y); A.append(dict(active_share=fr, period=per, twr_split=e1[-1], maxdd_split=dd(np.r_[1, e1]).max(), twr_static=e2[-1], maxdd_static=dd(np.r_[1, e2]).max(), floor_loss=1 - e1.min(), days_split_wins=int(w[0]) + 1 if len(w) else np.nan, days_double_static=np.log(2) / g, days_double_split=np.log(1 / fr + 1) / G))
    A = pd.DataFrame(A); A.to_csv(TAB / "30_active_equity.csv", index=False)
    print(r.pivot(index="candidate", columns="profile", values=["risk_per_R", "f_share", "log_growth_is", "cagr_2025-26", "maxdd_2025-26"]).round(3).to_string()); v = f[(f.horizon.isin(["1 г.", "10 л."])) & f.method.isin(["bootstrap", "stationary", "extreme"])]; print(v[["profile", "rule", "candidate", "source", "method", "horizon", "risk_per_R", "f_share", "cagr_median", "dd95", "dd99", "p_limit", "p_half", "p_loss", "years_to_double"]].round(3).to_string()); print(A.round(3).to_string())


if __name__ == "__main__":
    main()
