"""Методы книги, не вошедшие в основные разделы ТЗ: главы 1, 2, 4 и 8."""
from scipy import optimize, stats
from vince_models import *


def main():
    T, F = load(); D = streams(T, F); X = pd.DataFrame({s: D[s].R for s in SYS}); idx = X.index; i = window(idx, "IS"); V = X.to_numpy(); q = np.array([q_opt(V[i, j]) for j in range(6)]); R = []; add = lambda ch, m, k, v, n="": R.append(dict(chapter=ch, method=m, quantity=k, value=v, note=n))
    for lab, m in (("до 2025", i), ("2025–2026", ~i)):                       # глава 2: общий счёт против шести отдельных
        H = 1 + .1 * V[m] * q; sep = np.prod(H, 0).mean(); com = np.prod(H.mean(1)); add(2, "Общий и раздельные счета", f"TWR общий, {lab}", com, "0,1 f у каждой системы"); add(2, "Общий и раздельные счета", f"TWR раздельные, {lab}", sep)
    g1 = sum(np.log1p(q[j] * V[i, j]).mean() for j in range(6)) * 252; z = optimize.minimize(lambda v: -np.log(np.maximum(1 + V[i] @ v, 1e-9)).mean() * 1e4, q / 6, method="SLSQP", bounds=[(0, 1)] * 6, options=dict(maxiter=500, ftol=1e-12)); g2 = -z.fun / 1e4 * 252; add(2, "Потеря эффективности при одновременной торговле", "Сумма лог-роста систем по отдельности, в год", g1, "недостижимая сумма"); add(2, "Потеря эффективности при одновременной торговле", "Лог-рост одновременной торговли, в год", g2); add(2, "Потеря эффективности при одновременной торговле", "Доля сохранённого роста", g2 / g1)
    x = D["PORT"].R.to_numpy(); qf = q_opt(x[i])                             # глава 2: арксинус и доля времени в просадке
    for k in (.1, .25, .5, 1.):
        e = np.r_[1, np.cumprod(1 + k * qf * x[i])]; u = e < np.maximum.accumulate(e); d = np.diff(np.r_[0, u.astype(int), 0]); L = (np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max(); add(2, "Время в самой долгой просадке", f"Доля периода, {k:g} f", L / len(e), "Винс ждёт 35–55% на полном f")
    s = np.cumsum(x[i]); add(2, "Закон арксинуса", "Доля дней выше начального капитала", (s > 0).mean(), "без преимущества частыми были бы крайние значения 0 и 1"); add(2, "Чувствительность к худшему убытку", "Полное f: риск на 1 R", qf)
    for k in (1.5, 2, 3):
        y = x[i].copy(); y[y.argmin()] *= k; add(2, "Чувствительность к худшему убытку", f"Риск на 1 R, худший день ×{k:g}", q_opt(y))
    A = 1 + qf * x[i].mean(); add(2, "Фундаментальное уравнение", "Среднее геометрическое по формуле (A² − SD²)^½", (A * A - (qf * x[i].std()) ** 2) ** .5); add(2, "Фундаментальное уравнение", "Среднее геометрическое точно", np.exp(np.log1p(qf * x[i]).mean()))
    P = [("прежнее преимущество", .25, 1.), ("половина", .5, .5), ("нет преимущества", .25, 0.)]; g = lambda v: sum(p * np.log1p(v * (x[i] - (1 - k) * x[i].mean())).mean() for _, p, k in P); r = optimize.minimize_scalar(lambda v: -g(v), bounds=(0, qf), method="bounded"); add(4, "Сценарное f", "Риск на 1 R при трёх сценариях", r.x, "25% прежнее, 50% половина, 25% нет; вероятности заданы как сценарий"); add(4, "Сценарное f", "Доля полного f", r.x / qf)
    r_ = 1 + 0 * x; S = .5 * qf * x; sg = S[i].std() * 252 ** .5; act, e, w0 = np.zeros(len(x)), 1., 1.   # глава 8: страхование портфеля через дельту, пол 90% капитала на начало года
    for t in range(len(x)):
        if t == 0 or idx[t].year != idx[t - 1].year:
            w0, n0 = e, t
        tau = max((252 - (t - n0)) / 252, 1 / 252); d1 = (np.log(e / (.9 * w0)) + .5 * sg ** 2 * tau) / (sg * tau ** .5); act[t] = stats.norm.cdf(d1); e *= 1 + act[t] * S[t]
    for lab, m in (("до 2025", i), ("2025–2026", ~i)):
        for nm, y in (("0,5 f без страховки", S[m]), ("0,5 f со страховкой 90%", (act * S)[m]), ("постоянная та же средняя доля", act[i].mean() * S[m])):
            z = perf(y, False); add(8, "Страхование портфеля через дельту", f"Рост в год, {nm}, {lab}", z["cagr"]); add(8, "Страхование портфеля через дельту", f"Просадка, {nm}, {lab}", z["maxdd"])
    yr = pd.Series(act * S, idx).groupby(idx.year).apply(lambda v: np.prod(1 + v) - 1); add(8, "Страхование портфеля через дельту", "Худший год со страховкой", yr.min(), "пол −10% без учёта разрывов"); p = 1 - .8 ** .1; tot, ac = 1., .2; add(8, "Периодический перевод (8.02)", "Доля перевода в квартал", p, "80% неактивных, 10 кварталов")
    for a, b in pd.Series(qf * x, idx).groupby([idx.year, idx.quarter]):
        n = p * tot; ac = max(ac - n, 0); inact = tot - ac; ac *= np.prod(1 + b); tot = inact + ac
    add(8, "Периодический перевод (8.02)", "Капитал в конце 2026, начало 1", tot); add(8, "Периодический перевод (8.02)", "Активная доля в конце", ac / tot); d = pd.DataFrame(R); d.to_csv(TAB / "32_book_methods.csv", index=False); print(d.round(4).to_string())


if __name__ == "__main__":
    main()
