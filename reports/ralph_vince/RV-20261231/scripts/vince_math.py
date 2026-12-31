"""Формулы Винса и общая статистика."""
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy import optimize, stats


def growth(y, f):
    """Среднее геометрическое HPR = 1 + f·y, где y = сделка / |худшая сделка|. −1 = разорение."""
    h = 1 + np.outer(np.atleast_1d(f), y)
    with np.errstate(all="ignore"):
        g = np.exp(np.log(np.where(h > 0, h, np.nan)).mean(1)) - 1
    return np.where((h <= 0).any(1), -1.0, g)


def opt_f(x, w=None):
    """Эмпирическое f*: корень производной вогнутой функции mean(log(1 + f·y))."""
    x = np.asarray(x, float); w = np.full(len(x), 1 / len(x)) if w is None else np.asarray(w) / np.sum(w)
    if len(x) == 0 or (w * x).sum() <= 0:
        return 0.0
    if x.min() >= 0:
        return 1.0
    y = x / -x.min(); s = lambda f: float((w * y / (1 + f * y)).sum())
    return float(optimize.brentq(s, 0, 1 - 1e-12)) if s(1 - 1e-12) < 0 else 1.0


def normal_f(x, sig=3.0, n=2001, shrink=1.0, stretch=1.0):
    """Глава 3: f по нормальному распределению в пределах ±sig, с коэффициентами сжатия среднего и растяжения."""
    z = np.linspace(-sig, sig, n); p = stats.norm.pdf(z); v = np.mean(x) * shrink + z * np.std(x) * stretch
    return opt_f(v, p), -v.min()


def char_pdf(z, loc, scale, skew, kurt):
    """Характеристическая функция главы 4: (1/(|(X−LOC)·SCALE|^KURT + 1))^C."""
    u = z - loc
    with np.errstate(all="ignore"):
        k = np.abs(skew) ** np.abs(1 / np.where(u == 0, 1e-9, u))
    c = np.sqrt(np.maximum(1 + k * np.sign(z) * -np.sign(skew), 0)) if skew else 1.0
    return (1 / (np.abs(u * scale) ** kurt + 1)) ** c


GRID = np.linspace(-5, 5, 1001)


def fit_char(x):
    """Подгонка четырёх параметров по минимуму статистики Колмогорова — Смирнова (дискретная форма на ±5 сигм)."""
    z = np.sort((x - x.mean()) / x.std()); n = len(z); e = np.arange(1, n + 1) / n

    def ks(q):
        loc, sc, sk, ku = q
        if not (sc > .05 and -1 < sk < 1 and ku > .3):
            return 1.0
        p = np.cumsum(char_pdf(GRID, *q)); p /= p[-1]; F = np.interp(z, GRID, p)
        return max(np.abs(F - e).max(), np.abs(F - e + 1 / n).max())
    best = min(((ks((l, s, k, u)), (l, s, k, u)) for l in (-.3, 0, .3) for s in (.7, 1.2, 1.8, 2.6) for k in (-.4, 0, .4) for u in (1.5, 2.2, 3.)), key=lambda t: t[0])
    r = optimize.minimize(ks, best[1], method="Nelder-Mead", options=dict(maxiter=500, xatol=1e-3, fatol=1e-5))
    q = tuple(r.x) if r.fun < best[0] else best[1]; d = ks(q)
    return q, d, float(stats.kstwobign.sf(d * n ** .5))


def char_f(x, q):
    p = char_pdf(GRID, *q); v = x.mean() + GRID * x.std()
    return opt_f(v, p), -v.min()


def binned_f(x, k=25):
    """Глава 4: f по ячеистым данным (сценариям)."""
    c, e = np.histogram(x, k); m = (e[1:] + e[:-1]) / 2
    return opt_f(m[c > 0], c[c > 0]), -m[c > 0].min()


def dd(e):
    top = np.maximum.accumulate(np.maximum(e, e[0])); return 1 - e / top


def longest(flag):
    b = n = 0
    for v in flag:
        n = n + 1 if v else 0; b = max(b, n)
    return b


def runs_z(x):
    """Серийный тест Винса (1.01): Z < 0 — серии длиннее случайных (группировка), Z > 0 — чередование."""
    w = x > 0; n, W = len(x), int(w.sum()); L = n - W; X = 2 * W * L
    if W < 5 or L < 5:
        return np.nan, np.nan
    R = 1 + int((w[1:] != w[:-1]).sum()); z = (n * (R - .5) - X) / ((X * (X - n)) / (n - 1)) ** .5
    return z, R


def block_index(n, m, block, rng):
    """Индексы стационарного бутстрапа (Политис — Романо): m выборок длины n."""
    new = rng.random((m, n)) < 1 / block; new[:, 0] = True; start = rng.integers(0, n, (m, n)); pos = np.arange(n)
    last = np.maximum.accumulate(np.where(new, pos, 0), 1)
    return (np.take_along_axis(start, last, 1) + pos - last) % n


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); a = np.maximum.accumulate((m - np.arange(m)) * p[o]); r = np.empty(m); r[o] = np.minimum(a, 1); return r


def bh(p):
    p = np.asarray(p, float); o = np.argsort(p)[::-1]; m = len(p); a = np.minimum.accumulate(p[o] * m / (m - np.arange(m))); r = np.empty(m); r[o] = np.minimum(a, 1); return r


def trade_stats(R, pct, years, d=None):
    """Показатели по сделкам. R — в единицах риска, pct — доля цены входа."""
    w, l = R[R > 0], R[R <= 0]; n = len(R); p = len(w) / n; pay = w.mean() / -l.mean() if len(w) and len(l) else np.nan; c = R.cumsum(); c0 = np.r_[0, c]; u = np.maximum.accumulate(c0) - c0
    srt = np.sort(R)[::-1]; k = max(int(np.ceil(.05 * n)), 1)
    o = dict(trades=n, trades_per_year=n / years, net_R=c[-1], gross_profit_R=w.sum(), gross_loss_R=l.sum(), expectancy_R=R.mean(), expectancy_pct=100 * pct.mean(), profit_factor=w.sum() / -l.sum(), payoff=pay, win_rate=p, avg_win_R=w.mean(), avg_loss_R=l.mean(),
             median_R=np.median(R), best_R=R.max(), worst_R=R.min(), breakeven_win_rate=1 / (1 + pay), vince_edge=(1 + pay) * p - 1, sqn=R.mean() / R.std(ddof=1) * n ** .5, sqn100=R.mean() / R.std(ddof=1) * min(n, 100) ** .5, t_stat=R.mean() / R.std(ddof=1) * n ** .5, std_R=R.std(ddof=1), var_R=R.var(ddof=1), skew=stats.skew(R), ex_kurt=stats.kurtosis(R),
             maxdd_R=u.max(), max_win_streak=longest(R > 0), max_loss_streak=longest(R <= 0), tail_ratio=np.percentile(R, 95) / -np.percentile(R, 5), top5pct_share=srt[:k].sum() / R.sum() if R.sum() > 0 else np.nan, expectancy_no_best=srt[1:].mean(), **{f"P{q}_R": np.percentile(R, q) for q in (1, 5, 25, 75, 95, 99)})
    if d is not None and "sides" in d:
        gross = d.points.to_numpy() / d.price.to_numpy(); o["breakeven_cost_bp_side"] = 1e4 * gross.mean() / d.sides.mean(); o["actual_cost_bp_side"] = 1e4 * (d.cost / d.price / d.sides).mean(); o["mae_R"], o["mfe_R"], o["bars"] = d.mae_R.mean(), d.mfe_R.mean(), d.bars.mean()
    return o


def daily_stats(r, exposure=None):
    """Показатели дневного потока долей капитала с реинвестированием."""
    e = np.r_[1, np.cumprod(1 + r)]; D = dd(e); y = len(r) / 252; cagr = e[-1] ** (1 / y) - 1 if e[-1] > 0 else -1; neg = np.minimum(r, 0); down = np.sqrt((neg ** 2).mean()); md = D.max(); under = D > 1e-12
    ends = np.flatnonzero(np.diff(np.r_[0, under.astype(int), 0])).reshape(-1, 2); dur = ends[:, 1] - ends[:, 0] if len(ends) else np.array([0]); depth = [D[a:b].max() for a, b in ends] or [0]
    v95, v99 = np.percentile(r, 5), np.percentile(r, 1)
    o = dict(cagr=cagr, vol=r.std(ddof=1) * 252 ** .5, sharpe=r.mean() / r.std(ddof=1) * 252 ** .5, sortino=r.mean() / down * 252 ** .5, downside=down * 252 ** .5, maxdd=md, avg_dd=np.mean(depth), max_dd_days=int(dur.max()), avg_dd_days=dur.mean(), time_under_water=under.mean(), ulcer=np.sqrt((D ** 2).mean()), recovery_factor=(e[-1] - 1) / md, calmar=cagr / md, mar=cagr / md, return_over_dd=(e[-1] - 1) / md,
             omega=np.maximum(r, 0).sum() / -neg.sum(), var95=-v95, var99=-v99, es95=-r[r <= v95].mean(), es99=-r[r <= v99].mean(), twr=e[-1])
    if exposure:
        o["exposure"] = exposure; o["return_over_exposure"] = cagr / exposure
    return o
