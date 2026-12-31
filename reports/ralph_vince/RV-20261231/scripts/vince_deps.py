"""Раздел 5: серии, корреляции, условное ожидание, правила после серий. Отбор до 2025 года, проверка 2025–2026."""
from vince_models import *
from scipy import stats

NP = 2000


def acf(x, L=30):
    x = x - x.mean(); v = (x * x).sum(); return np.array([(x[k:] * x[:-k]).sum() / v if k < len(x) - 5 else np.nan for k in range(1, L + 1)])


def streak_before(flag):
    n = np.zeros(len(flag), int)
    for i in range(1, len(flag)):
        n[i] = n[i - 1] + 1 if flag[i - 1] else 0
    return n


def flags(R):
    """Крупная сделка: модуль больше медианного модуля уже закрытых сделок того же знака."""
    big = np.zeros(len(R), bool)
    for sg in (1, -1):
        v = pd.Series(np.where(R * sg > 0, np.abs(R), np.nan)); med = v.expanding(5).median().shift().ffill(); big |= ((R * sg > 0) & (v > med)).to_numpy()
    return dict(win=R > 0, loss=R <= 0, big_win=(R > 0) & big, big_loss=(R <= 0) & big)


RULES = [(f"{act} после {k} {'убытков' if t == 'loss' else 'прибылей'}", t, k, m) for t in ("loss", "win") for k in range(1, 6) for act, m in (("пропуск", 0.), ("удвоение", 2.), ("половина", .5))]


def pair(a):
    s, g, d = a; rng = np.random.default_rng(SEED + g); R = d.R.to_numpy(); m = (d.entry < OOS).to_numpy(); X = R[m]; n = len(X); o = dict(system=s, asset=d.asset.iloc[0], n_is=n, n_oos=len(R) - n)
    z, r = runs_z(X); o |= dict(runs=r, z=z, p_runs=2 * stats.norm.sf(abs(z)))
    if len(R) - n > 30:
        o["z_oos"] = runs_z(R[~m])[0]; o["rho1_oos"] = np.corrcoef(R[~m][1:], R[~m][:-1])[0, 1]
    o["pearson"], o["p_pearson"] = stats.pearsonr(X[1:], X[:-1]); o["spearman"], o["p_spearman"] = stats.spearmanr(X[1:], X[:-1]); A = []
    for nm, v in (("R", X), ("знак", np.sign(X)), ("модуль", np.abs(X)), ("убыток", (X <= 0) * 1.)):
        L = min(30, n // 4); c = acf(v, 30); q = n * (n + 2) * np.nansum(c[:L] ** 2 / (n - np.arange(1, L + 1))); o["p_lb_" + nm] = stats.chi2.sf(q, L); A += [dict(system=s, asset=o["asset"], series=nm, lag=k + 1, acf=c[k], band=1.96 / n ** .5) for k in range(30)]
    return o, A


def shuffled_within(R, g, rng):
    return R[np.lexsort((rng.random(len(R)), g))]


def cond(a):
    s, d = a; rng = np.random.default_rng(SEED); out = []; d = d.sort_values(["asset", "entry"]); g = pd.factorize(d.asset)[0]
    for per in ("IS", "2025-26"):
        w = window(d.entry, per); R, G = d.R.to_numpy()[w], g[w]; cut = np.flatnonzero(np.diff(G)) + 1
        S = lambda R: {t: np.concatenate([streak_before(flags(p)[t]) for p in np.split(R, cut)]) for t in ("win", "loss", "big_win", "big_loss")}
        real = S(R); base = R.mean(); K = np.arange(1, 16); obs = {t: np.array([R[v == k].mean() if (v == k).sum() >= 10 else np.nan for k in K]) for t, v in real.items()}; cnt = {t: [int((v == k).sum()) for k in K] for t, v in real.items()}; ex = {t: np.zeros(15) for t in real}; B = 500 if per == "IS" else 200
        for _ in range(B):
            Y = shuffled_within(R, G, rng); q = S(Y)
            for t, v in q.items():
                nn = np.bincount(np.minimum(v, 16), minlength=17)[1:16]; ss = np.bincount(np.minimum(v, 16), Y, 17)[1:16]
                with np.errstate(all="ignore"):
                    ex[t] += np.abs(ss / nn - base) >= np.abs(obs[t] - base)
        out += [dict(system=s, period=per, after=t, streak=k + 1, n=cnt[t][k], expectancy_R=obs[t][k], base_R=base, p=(1 + ex[t][k]) / (B + 1) if np.isfinite(obs[t][k]) else np.nan) for t in real for k in range(15)]
    return out


def rules(a):
    s, d = a; out = []; d = d.sort_values(["asset", "entry"])
    for per in ("IS", "2025-26"):
        e = d[window(d.entry, per)]; base = e.R.to_numpy(); st = {t: np.concatenate([streak_before(flags(p.R.to_numpy())[t]) for _, p in e.groupby("asset")]) for t in ("loss", "win")}
        for nm, t, k, m in RULES:
            hit = st[t] >= k; w = np.where(hit, m, 1.); y = w * base
            if per == "IS" and hit.sum() < 30:
                continue
            x = np.where(hit, (m - 1) * (base - base.mean()), 0)                       # выигрыш правила сверх простой смены среднего размера
            tt = x.sum() / (x.std() * len(x) ** .5) if x.std() > 0 else np.nan; out.append(dict(system=s, period=per, rule=nm, hits=int(hit.sum()), expectancy_base=base.mean(), expectancy_per_size=y.sum() / w.sum(), sqn_base=base.mean() / base.std(), sqn_rule=y.mean() / y.std(), t=tt, p=stats.norm.sf(tt)))
    return out


def main():
    T, _ = load(); T = T.sort_values("entry"); g = [(s, i, T[(T.system == s) & (T.asset == a)]) for i, (s, a) in enumerate((s, a) for s in SYS for a in CORE)]
    with ProcessPoolExecutor(4) as e:
        P = list(e.map(pair, g)); C = list(e.map(cond, [(s, T[T.system == s]) for s in SYS])); U = list(e.map(rules, [(s, T[T.system == s]) for s in SYS]))
    d = pd.DataFrame([p[0] for p in P]); pc = [c for c in d if c.startswith("p_")]; f = d[pc].to_numpy().ravel(); ok = np.isfinite(f); h = np.full(len(f), np.nan); b = h.copy(); h[ok], b[ok] = holm(f[ok]), bh(f[ok])
    d[["holm_" + c[2:] for c in pc]] = h.reshape(len(d), -1); d[["bh_" + c[2:] for c in pc]] = b.reshape(len(d), -1); d.to_csv(TAB / "03_dependence.csv", index=False); pd.DataFrame([x for p in P for x in p[1]]).to_csv(TAB / "03_acf.csv", index=False)
    c = pd.DataFrame([x for y in C for x in y]); m = (c.period == "IS") & c.p.notna(); c.loc[m, "holm"], c.loc[m, "bh"] = holm(c.p[m]), bh(c.p[m]); c.to_csv(TAB / "04_conditional_expectancy.csv", index=False)
    u = pd.DataFrame([x for y in U for x in y]); m = u.period == "IS"; u.loc[m, "holm"], u.loc[m, "bh"] = holm(u.p[m].fillna(1)), bh(u.p[m].fillna(1)); u.to_csv(TAB / "05_sequence_rules.csv", index=False)
    H = []                                                                             # восемь гипотез: объединённая оценка по системам (IS) и та же величина в 2025–2026
    for s in SYS:
        for per in ("IS", "2025-26"):
            e = T[(T.system == s) & window(T.entry, per)].sort_values(["asset", "entry"]); pr = e.groupby("asset").R.shift(); ok = pr.notna(); R, Q = e.R[ok].to_numpy(), pr[ok].to_numpy(); st = np.concatenate([streak_before(p.R.to_numpy() <= 0) - streak_before(p.R.to_numpy() > 0) for _, p in e.groupby("asset")])[ok]
            l, w = R[Q <= 0], R[Q > 0]; t, p = stats.ttest_ind(l, w, equal_var=False); r5 = stats.spearmanr(Q, R); r6 = stats.spearmanr(st, R); H.append(dict(system=s, period=per, after_loss=l.mean(), after_win=w.mean(), diff=l.mean() - w.mean(), p_diff=p, size_rho=r5[0], p_size=r5[1], streak_rho=r6[0], p_streak=r6[1]))
    h = pd.DataFrame(H); m = h.period == "IS"
    for k in ("diff", "size", "streak"):
        h.loc[m, "holm_" + k] = holm(h.loc[m, "p_" + k])
    h.to_csv(TAB / "05_hypotheses.csv", index=False)
    print("пары, значимые после Холма:", {x: int((d["holm_" + x[2:]] < .05).sum()) for x in pc}, "BH:", {x: int((d["bh_" + x[2:]] < .05).sum()) for x in pc}); print("Z:", d.z.describe().round(2).to_dict())
    print(c[(c.bh < .1)].round(3).to_string()); print(h.round(3).to_string()); top = u[(u.period == "IS")].sort_values("p").groupby("system").head(2); print(top.merge(u[u.period == "2025-26"], on=["system", "rule"], suffixes=("", "_o"))[["system", "rule", "hits", "sqn_base", "sqn_rule", "p", "holm", "bh", "sqn_base_o", "sqn_rule_o", "p_o"]].round(4).to_string())


if __name__ == "__main__":
    main()
