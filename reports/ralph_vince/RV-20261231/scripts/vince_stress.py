"""Раздел 9: стресс-тесты. Результат каждой сделки меняется по правилу сценария, разница вносится в день выхода."""
from vince_models import *

REP = 20


def scen(d, base, rng):
    """(группа, сценарий, механизм, новые R, маска оставленных сделок)."""
    R = d.R.to_numpy(); n = len(R); W, L = np.flatnonzero(R > 0), np.flatnonzero(R <= 0); keep = np.ones(n, bool); st = d.asset.map(STEP).to_numpy() / d.risk.to_numpy() * d.sides.to_numpy(); fe = d.asset.map(FEE).to_numpy() * d.price.to_numpy() / d.risk.to_numpy() * d.sides.to_numpy(); o = np.argsort(-R)
    yield "база", "база C", "без изменений", R, keep
    for x in (.1, .2, .3, .5, .75):
        yield "преимущество", f"Expectancy −{x:.0%}", "R − x·среднее", R - x * max(R.mean(), 0), keep
    for p in (2, 5, 10):
        v = R.copy(); i = rng.choice(W, min(round(p / 100 * n), len(W)), False); v[i] = rng.choice(R[L], len(i)); yield "преимущество", f"Win Rate −{p} п.п.", "случайные прибыли заменены случайными убытками", v, keep
    for x in (.1, .2, .3, .5):
        yield "преимущество", f"Average Win −{x:.0%}", "прибыли × (1 − x)", np.where(R > 0, R * (1 - x), R), keep
    for x in (.1, .2, .3, .5):
        yield "преимущество", f"Average Loss +{x:.0%}", "убытки × (1 + x)", np.where(R <= 0, R * (1 + x), R), keep
    for k in (1.25, 1.5, 2, 3, 5, 10):
        v = R.copy(); v[R.argmin()] *= k; yield "крайний убыток", f"Largest Loss ×{k:g}", "худшая сделка × k", v, keep
    for k in (2, 3):
        yield "исполнение", f"Комиссия ×{k}", "добавлена комиссия (k − 1) раз на каждую сторону", R - (k - 1) * fe, keep
    for k in (1, 2, 4):
        yield "исполнение", f"Проскальзывание +{k} шаг.", "k шагов цены на каждую сторону", R - k * st, keep
    v = R - st * 2 * (d.risk_pct > d.risk_pct.median()).to_numpy(); yield "исполнение", "Спред шире при высокой волатильности", "+2 шага на сторону, если ATR/цена выше медианы", v, keep
    for p in (.1, .25, .5):
        yield "исполнение", f"Пропуск {p:.0%} сигналов", "случайные сделки не открыты", R, rng.random(n) > p
    v = R.copy(); i = rng.random(n) < .01; v[i] -= 2 / 3; yield "исполнение", "Разрыв цены", "1% сделок теряет ещё 2 ATR", v, keep
    v = R.copy(); i = rng.random(n) < .03; v[i] -= 2 / 3; yield "исполнение", "Разрыв цены, 3% сделок", "3% сделок теряют ещё 2 ATR", v, keep
    for k in (1, 3, 5, 10):
        m = keep.copy(); m[o[:k]] = False; yield "концентрация", f"Без {k} лучших", "сделки удалены", R, m
    for p in (.01, .05, .1):
        m = keep.copy(); m[o[:max(int(np.ceil(p * len(W))), 1)]] = False; yield "концентрация", f"Без верхних {p:.0%} прибылей", "сделки удалены", R, m
    for lab, f in (("месяца", "M"), ("квартала", "Q"), ("года", "Y")):
        k = d.exit.dt.to_period(f); b = pd.Series(R).groupby(k.to_numpy()).sum().idxmax(); yield "концентрация", f"Без лучшего {lab}", "сделки периода удалены", R, (k != b).to_numpy()


def measure(d, day, R, keep, w):
    dv = pd.Series(np.where(keep, R, 0) - d.R.to_numpy(), d.exit.dt.normalize().to_numpy()); dv = weekday(dv.groupby(level=0).sum()); x = (day.add(dv.reindex(day.index, fill_value=0) * w)).to_numpy(); r = R[keep]; g = Q0 * x; p = perf(g, False); q = q_opt(x)
    return dict(trades=len(r), expectancy_R=r.mean(), profit_factor=r[r > 0].sum() / -r[r <= 0].sum(), win_rate=(r > 0).mean(), sharpe=p["sharpe"], cagr=p["cagr"], maxdd=p["maxdd"], q_full=q)


def run(a):
    o, per = a; T, F = load(); D = streams(T, F)[o].R; D = D[window(D.index, per)]; d = (T if o == "PORT" else T[T.system == o]); d = d[window(d.entry, per)].reset_index(drop=True); w = 1 / len(SYS) if o == "PORT" else 1.; A = []
    for k in range(REP):
        rng = np.random.default_rng(SEED + k)
        for g, s, m, R, keep in scen(d, None, rng):
            if k and not ("Win Rate" in s or "Пропуск" in s or "Разрыв" in s):
                continue
            A.append(dict(object=o, period=per, group=g, scenario=s, mechanism=m) | measure(d, D, np.asarray(R), keep, w))
    c = ["object", "period", "group", "scenario", "mechanism"]; A = pd.DataFrame(A).groupby(c, sort=False, as_index=False).mean(); R = d.R; pf = R[R > 0].sum() / -R[R <= 0].sum(); W, L = R[R > 0].mean(), R[R <= 0].mean(); cost = d.cost / d.risk; srt = np.sort(R)[::-1]; cs = R.sum() - np.cumsum(srt); nb = int(np.argmax(cs <= 0)) + 1 if R.sum() > 0 else 0
    crit = dict(object=o, period=per, expectancy_R=R.mean(), critical_win_rate_drop_pp=100 * max(R.mean(), 0) / (W - L), critical_avg_win_cut=1 - 1 / pf, critical_avg_loss_growth=pf - 1, critical_cost_multiple=d.gross_R.sum() / cost.sum(), best_trades_to_zero=nb, best_trades_share=nb / len(R))
    return A, crit


def late(a):
    s, kw, lab = a; P, G = [], []
    for m in CORE:
        d, x = trades(s, m, **kw); x.attrs = {}; P.append(d); G.append(x)
    d = pd.concat(P); x = weekday(pd.concat(G, axis=1).fillna(0).sum(axis=1)); o = []
    for per in ("IS", "2025-26", "ALL"):
        r = d.R[window(d.entry, per)]; y = x[window(x.index, per)].to_numpy(); p = perf(Q0 * y, False); o.append(dict(object=s, period=per, group="исполнение", scenario=lab[0], mechanism=lab[1], trades=len(r), expectancy_R=r.mean(), profit_factor=r[r > 0].sum() / -r[r <= 0].sum(), win_rate=(r > 0).mean(), sharpe=p["sharpe"], cagr=p["cagr"], maxdd=p["maxdd"], q_full=q_opt(y)))
    return o, (s, lab[0], x)


def main():
    J = [(o, p) for o in OBJ for p in ("IS", "2025-26", "ALL")]; K = [(s, dict(lag=l), (f"Задержка {l} бар", "исполнение на l баров позже")) for s in SYS for l in (1, 2)] + [(s, dict(gapfail=True), ("Стоп не исполнен", "выход на следующем открытии вместо уровня стопа")) for s in ("BB_H4", "BB_H1")]
    with ProcessPoolExecutor(3) as e:
        A = list(e.map(run, J)); L = list(e.map(late, K))
    extra = []
    for lab in ("Задержка 1 бар", "Задержка 2 бар", "Стоп не исполнен"):
        have = {s: x for _, (s, l, x) in L if l == lab}; T, F = load(); D = streams(T, F)
        x = sum(have.get(s, D[s].R).reindex(D["PORT"].index, fill_value=0) for s in SYS) / len(SYS)
        for per in ("IS", "2025-26", "ALL"):
            y = x[window(x.index, per)].to_numpy(); p = perf(Q0 * y, False); extra.append(dict(object="PORT", period=per, group="исполнение", scenario=lab, mechanism="то же, портфель", sharpe=p["sharpe"], cagr=p["cagr"], maxdd=p["maxdd"], q_full=q_opt(y)))
    d = pd.concat([a[0] for a in A] + [pd.DataFrame([x for l in L for x in l[0]]), pd.DataFrame(extra)]); d.to_csv(RUN / "10_Stress_Tests.csv", index=False, float_format="%.6g"); c = pd.DataFrame([a[1] for a in A]); c.to_csv(TAB / "13_critical_points.csv", index=False)
    print(d[d.period == "ALL"].pivot_table(index="scenario", columns="object", values="sharpe", sort=False).round(2).to_string()); print(c.round(3).to_string())


if __name__ == "__main__":
    main()
