"""Раздел 10: чувствительность, walk-forward (скользящий и якорный), PBO, DSR, SPA, purged CV, деградация IS → OOS."""
import itertools

from scipy import stats
from vince_models import *

NAMES = {k: list(v["params"]) for k, v in CFG["systems"].items()}
INT = {"trend", "window", "period", "hold", "fast", "slow", "adx", "fading"}
NB = {"SAR_H4": dict(step=[.005, .01, .02], trend=[100, 150, 200, 250, 300], stop=[2., 3., 4.]), "SMA_H4": dict(window=[80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 300, 350, 400]), "EMA_H4": dict(fast=[10, 15, 20, 30], slow=[40, 60, 80, 100, 130], band=[0., .5, 1.]), "BB_H4": dict(period=[60, 80, 100, 120, 150], mult=[1.5, 2., 2.5], hold=[5, 10, 20]), "BB_H1": dict(period=[60, 80, 100, 120, 150], mult=[1.5, 2., 2.5], hold=[5, 10, 20]), "DON_H1": dict(window=[10, 15, 20, 30, 40, 60], adx=[7, 14, 21], fading=[2, 3, 4])}


def series(a):
    s, p = a; g, n, R = [], [], []
    for m in CORE:
        d, x = trades(s, m, p); x.attrs = {}; g.append(x); R.append(d[["entry", "R"]])
    x = weekday(pd.concat(g, axis=1).fillna(0).sum(axis=1)); R = pd.concat(R); return s, p, x, R


def stat(x, R, per):
    v = x[window(x.index, per)].to_numpy(); r = R.R[window(R.entry, per)].to_numpy(); q = perf(Q0 * v, False); dn = np.sqrt((np.minimum(v, 0) ** 2).mean())
    return dict(period=per, trades=len(r), expectancy_R=r.mean(), profit_factor=r[r > 0].sum() / -r[r <= 0].sum(), sharpe=q["sharpe"], sortino=v.mean() / dn * 252 ** .5, cagr=q["cagr"], maxdd=q["maxdd"], q_full=q_opt(v))


def grid(s):
    base = dict(zip(NAMES[s], PAR[s])); g = NB[s]; return [tuple((base | dict(zip(g, v))).values()) for v in itertools.product(*g.values())]


def pbo(X, S=16):
    """CSCV Бейли — Лопеса де Прадо. X: дни × варианты."""
    B = np.array_split(np.arange(len(X)), S); sm = np.array([X[b].sum(0) for b in B]); sq = np.array([(X[b] ** 2).sum(0) for b in B]); n = np.array([len(b) for b in B]); out = []; ps = []
    for c in itertools.combinations(range(S), S // 2):
        i = np.zeros(S, bool); i[list(c)] = True; f = lambda k: (lambda m, v: m / np.sqrt(np.maximum(v - m * m, 1e-18)))(sm[k].sum(0) / n[k].sum(), sq[k].sum(0) / n[k].sum()); a, b = f(i), f(~i); j = a.argmax(); w = (stats.rankdata(b)[j]) / (len(b) + 1); out.append(np.log(w / (1 - w))); ps.append((a[j], b[j]))
    ps = np.array(ps) * 252 ** .5; return (np.array(out) <= 0).mean(), np.polyfit(ps[:, 0], ps[:, 1], 1)[0], (ps[:, 1] < 0).mean()


def dsr(x, trials_sr, N):
    """Deflated Sharpe: вероятность, что Шарп выше максимума N случайных испытаний."""
    sr = x.mean() / x.std(ddof=1); v = np.var(trials_sr, ddof=1); e = .5772156649; s0 = v ** .5 * ((1 - e) * stats.norm.ppf(1 - 1 / N) + e * stats.norm.ppf(1 - 1 / (N * np.e))); return stats.norm.cdf((sr - s0) * (len(x) - 1) ** .5 / (1 - stats.skew(x) * sr + (stats.kurtosis(x, fisher=False) - 1) / 4 * sr * sr) ** .5), s0 * 252 ** .5


def spa(X, rng, B=2000):
    """Hansen SPA против нулевой позиции."""
    n, k = X.shape; m = X.mean(0); I = block_index(n, B, 20, rng); bm = np.stack([X[i].mean(0) for i in I]); w = np.maximum(bm.std(0) * n ** .5, 1e-12); t = max((n ** .5 * m / w).max(), 0); out = {}
    for lab, g in (("lower", np.maximum(m, 0)), ("consistent", m * (m >= -w / n ** .5 * np.sqrt(2 * np.log(np.log(n))))), ("upper", m)):
        out["spa_" + lab] = ((n ** .5 * (bm - g) / w).max(1).clip(0) >= t).mean()
    return out


def splits(idx, mode):
    """Отбор на 3 годах (rolling) или на всей прошлой истории (anchored); тест — следующий год; 10 дней между ними убраны."""
    for y in range(2018, 2027):
        te = idx.year == y; hi = pd.Timestamp(y, 1, 1) - pd.Timedelta(days=14); lo = pd.Timestamp(y - 3, 1, 1) if mode == "rolling" else idx[0]; tr = (idx >= lo) & (idx < hi); yield y, tr, te


def main():
    J = []; tag = []
    for s in SYS:
        for i, k in enumerate(NAMES[s]):
            for c in (-.3, -.2, -.1, -.05, 0, .05, .1, .2, .3):
                p = list(PAR[s]); v = p[i] * (1 + c); p[i] = max(int(round(v)), 2 if k != "fading" else 1) if k in INT else v; J.append((s, tuple(p))); tag.append((s, k, c, p[i]))
    G = {s: grid(s) for s in SYS}; U = list(dict.fromkeys(J + [(s, p) for s in SYS for p in G[s]]))
    with ProcessPoolExecutor(3) as e:
        Z = {(s, p): (x, R) for s, p, x, R in e.map(series, U, chunksize=2)}
    d = pd.DataFrame([dict(system=s, param=k, change=c, value=v) | stat(*Z[j], per) for (s, k, c, v), j in zip(tag, J) for per in ("IS", "2025-26")]); d.to_csv(TAB / "14_sensitivity.csv", index=False)
    pd.DataFrame([dict(system=s, **{"p_" + k: v for k, v in zip(NAMES[s], p)}) | stat(*Z[s, p], per) for s in SYS for p in G[s] for per in ("IS", "2025-26", "ALL")]).to_csv(TAB / "15_parameter_grid.csv", index=False)
    wf, curves, ov, pcv = [], {}, [], []; rng = np.random.default_rng(SEED)
    for s in SYS:
        X = pd.DataFrame({i: Z[s, p][0] for i, p in enumerate(G[s])}).fillna(0); base = G[s].index(PAR[s]) if PAR[s] in G[s] else None; idx = X.index; V = X.to_numpy(); sr = lambda m: V[m].mean(0) / np.maximum(V[m].std(0), 1e-12)
        for mode in ("rolling", "anchored"):
            C = []; 
            for y, tr, te in splits(idx, mode):
                j = int(sr(tr).argmax()); q = q_opt(V[tr, j]); C.append(pd.DataFrame(dict(R=V[te, j], q=q), idx[te])); wf.append(dict(system=s, mode=mode, year=y, params=str(dict(zip(NAMES[s], G[s][j]))), sharpe_train=sr(tr)[j] * 252 ** .5, sharpe_test=sharpe(V[te, j]), sharpe_fixed=sharpe(V[te, base]), q_full_train=q, growth_full_f=np.log(np.maximum(1 + q * V[te, j], 1e-9)).sum(), growth_quarter_f=np.log(np.maximum(1 + .25 * q * V[te, j], 1e-9)).sum()))
            curves[s, mode] = pd.concat(C).assign(fixed=lambda c: X[base].reindex(c.index))
        m = window(idx, "IS"); P, sl, neg = pbo(V[m]); N = len(G[s]); D, s0 = dsr(V[m, base], sr(m), N); D2, _ = dsr(V[m, base], sr(m), 1000); full = np.ones(len(V), bool)
        ov.append(dict(system=s, variants=N, sharpe_is=sharpe(V[m, base]), sharpe_rank_is=stats.rankdata(-sr(m))[base], pbo=P, slope=sl, p_test_negative=neg, expected_max_sharpe=s0, dsr=D, dsr_1000=D2) | spa(V[m], rng) | {"spa_all_" + k[4:]: v for k, v in spa(V, rng).items()} | dict(spa_oos=spa(V[~m], rng)["spa_consistent"]))
        k = 6; F = np.array_split(np.flatnonzero(m), k)                                 # purged CV: 6 блоков, 10 дней вокруг теста удалены
        for c in itertools.combinations(range(k), 2):
            te = np.zeros(len(V), bool); te[np.concatenate([F[i] for i in c])] = True; near = np.convolve(te, np.ones(21), "same") > 0; tr = m & ~near; j = int(sr(tr).argmax()); pcv.append(dict(system=s, test=str(c), sharpe_train=sr(tr)[j] * 252 ** .5, sharpe_test=sharpe(V[te, j]), sharpe_fixed=sharpe(V[te, base])))
    wf = pd.DataFrame(wf); wf.to_csv(TAB / "16_walk_forward.csv", index=False); pd.to_pickle(curves, WORK / "wf_curves.pkl"); ov = pd.DataFrame(ov); ov.to_csv(TAB / "17_overfitting.csv", index=False); pcv = pd.DataFrame(pcv); pcv.to_csv(TAB / "18_purged_cv.csv", index=False)
    T, F = load(); D = streams(T, F); r = []
    for o in OBJ:
        t = (T if o == "PORT" else T[T.system == o])[["entry", "R"]]
        for per in ("IS", "OOS", "FINAL", "2025-26"):
            r.append(dict(object=o) | stat(D[o].R, t, per))
    r = pd.DataFrame(r); r.to_csv(TAB / "19_is_oos.csv", index=False)
    print(d.pivot_table(index=["system", "param"], columns=["period", "change"], values="sharpe").round(2).to_string()); print(ov.round(3).to_string()); W = []
    for (s, mode), c in curves.items():
        W.append(dict(system=s, mode=mode, wf_sharpe=sharpe(c.R), fixed_sharpe=sharpe(c.fixed), wf_2025=sharpe(c.R[c.index >= OOS]), fixed_2025=sharpe(c.fixed[c.index >= OOS]), growth_full_f=np.log(np.maximum(1 + c.q * c.R, 1e-9)).mean() * 252, growth_quarter_f=np.log(np.maximum(1 + .25 * c.q * c.R, 1e-9)).mean() * 252))
    W = pd.DataFrame(W); W.to_csv(TAB / "16_walk_forward_summary.csv", index=False); print(W.round(3).to_string()); print(pcv.groupby("system")[["sharpe_train", "sharpe_test", "sharpe_fixed"]].agg(["mean", "min"]).round(2).to_string()); print(r.round(3).to_string())


if __name__ == "__main__":
    main()
