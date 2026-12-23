"""Производные RSI для статистической проверки. Все значения причинны; словарь NAME — формулы и группы ТЗ (раздел 10)."""
import numpy as np
import pandas as pd
from numba import njit

from osc import lib, parts, rsi

HTF = {"M1": "H1", "M10": "H4", "H1": "D1"}
NAME = {
    **{f"rsi{n}": (f"RSI({n})", "положение") for n in (2, 5, 14, 28, 56, 112, 224)},
    "pct250": ("перцентиль RSI14 за 250 баров", "положение"), "z250": ("z-оценка RSI14 за 250 баров", "положение"), "ma_dist": ("RSI14 − SMA(RSI14, 14)", "положение"), "ext": ("|RSI14 − 50|", "положение"),
    "vel1": ("RSI14 − RSI14[−1]", "динамика"), "vel5": ("RSI14 − RSI14[−5]", "динамика"), "acc": ("vel5 − vel5[−5]", "динамика"), "slope20": ("наклон регрессии RSI14 на 20 барах", "динамика"),
    "rvol": ("σ приращений RSI14 за 20 баров", "динамика"), "reff": ("эффективность пути RSI14 за 20 баров", "динамика"), "ramp": ("размах RSI14 за 50 баров", "динамика"),
    "age_hi": ("баров подряд RSI14 > 70", "время"), "age_lo": ("баров подряд RSI14 < 30", "время"), "age50": ("± баров по одну сторону от 50", "время"), "ncross": ("пересечений уровня 50 за 100 баров", "время"), "since_x": ("± баров после последнего выхода за 30/70", "время"),
    "inten": ("ln((AG+AL)/C), n = 14", "компоненты"), "freq": ("доля растущих баров за 14", "компоненты"), "amp": ("ln(средний рост / среднее падение) за 14", "компоненты"), "vg": ("ln AG14/AG14[−5]", "компоненты"), "vl": ("ln AL14/AL14[−5]", "компоненты"), "jump": ("знак и доля крупнейшего изменения в 14 барах", "компоненты"),
    "fs2_14": ("RSI2 − RSI14", "несколько RSI"), "fs14_56": ("RSI14 − RSI56", "несколько RSI"), "ens": ("среднее RSI 2, 5, 14, 28, 56, 112", "несколько RSI"), "ens_sd": ("разброс того же ансамбля", "несколько RSI"), "order": ("согласованность порядка ансамбля", "несколько RSI"),
    "htf": ("RSI14 старшего ТФ, закрытые бары", "межтаймфреймовые"), "htf_gap": ("RSI14 − RSI14 старшего ТФ", "межтаймфреймовые"),
    "div20": ("наклон цены − наклон RSI14 за 20 баров, z-оценки", "дивергенции"), "div_cls": ("классическая дивергенция: +1 бычья, −1 медвежья", "дивергенции"), "div_hid": ("скрытая дивергенция: +1 бычья, −1 медвежья", "дивергенции"),
    "ph_age": ("± возраст фазы RSI14 (разворот 10 п.)", "жизненный цикл"), "ph_amp": ("± амплитуда фазы RSI14", "жизненный цикл"),
    "mom14": ("ход за 14 баров / (σ·√14)", "контроль"), "mom2": ("ход за 2 бара / (σ·√2)", "контроль"), "don50": ("место в канале 50 баров", "контроль"), "stoch14": ("стохастик 14", "контроль"), "ema50": ("(C − EMA50)/ATR14", "контроль"), "rv20": ("ln σ за 20 баров", "контроль"), "er20": ("|ER20|", "контроль"), "adx14": ("ADX14", "контроль"),
}
SYM = ("ext", "rvol", "reff", "ramp", "ncross", "inten", "ens_sd", "rv20", "er20", "adx14")      # без знака: осмысленны для rv, er, cont


@njit(cache=True)
def runs(m):
    y = np.zeros(len(m)); k = 0
    for i in range(len(m)):
        k = k + 1 if m[i] else 0; y[i] = k
    return y


@njit(cache=True)
def pivots_div(p, r, a, left, right, dmin, dmax, dr, dp):
    """Дивергенции по последним двум подтверждённым экстремумам цены закрытия. Экстремум на баре i становится известен только
    на баре i + right. → классическая и скрытая (+1/−1 на баре подтверждения)."""
    n = len(p); C = np.zeros(n, np.int8); K = np.zeros(n, np.int8); hi = -1; lo = -1
    for t in range(left + right, n):
        i = t - right
        if r[i] != r[i] or a[i] != a[i]:
            continue
        H = True; L = True
        for j in range(i - left, t + 1):
            if j != i:
                if p[j] >= p[i]:
                    H = False
                if p[j] <= p[i]:
                    L = False
                if not (H or L):
                    break
        if H:
            if hi >= 0 and dmin <= i - hi <= dmax and abs(r[i] - r[hi]) >= dr and abs(p[i] - p[hi]) >= dp * a[i]:
                if p[i] > p[hi] and r[i] < r[hi]:
                    C[t] = -1
                elif p[i] < p[hi] and r[i] > r[hi]:
                    K[t] = -1
            hi = i
        if L:
            if lo >= 0 and dmin <= i - lo <= dmax and abs(r[i] - r[lo]) >= dr and abs(p[i] - p[lo]) >= dp * a[i]:
                if p[i] < p[lo] and r[i] > r[lo]:
                    C[t] = 1
                elif p[i] > p[lo] and r[i] < r[lo]:
                    K[t] = 1
            lo = i
    return C, K


@njit(cache=True)
def decay(e, k):
    """Событие держится k баров."""
    y = np.zeros(len(e)); s = 0; c = 0
    for i in range(len(e)):
        if e[i] != 0:
            s = e[i]; c = k
        y[i] = s if c > 0 else 0; c -= 1
    return y


def htf_rsi(b, tf, n=14):
    """RSI старшего ТФ, известный на закрытии младшего бара: последний полностью закрытый старший бар."""
    B = lib.load(b.ticker, tf) if not getattr(b, "mir", False) else None
    if B is None:                                            # зеркало: старший ряд собирается из зеркального младшего
        t = pd.Series(b.c, b.t); key = b.t.floor(f"{lib.MIN[tf]}min") if tf != "D1" else b.t.normalize(); c = t.groupby(key).last(); ct, cc = c.index, c.to_numpy()
    else:
        ct, cc = B.t, B.c
    d = np.diff(cc, prepend=np.nan); g, s = lib.smooth(np.maximum(d, 0), n, 0), lib.smooth(np.maximum(-d, 0), n, 0)
    with np.errstate(all="ignore"):
        r = 100 * g / (g + s)
    end = ct + pd.Timedelta(minutes=lib.MIN[tf]); now = b.t + pd.Timedelta(minutes=lib.MIN[b.tf])
    i = np.searchsorted(end.values, now.values, side="right") - 1
    return np.where(i >= 0, r[np.maximum(i, 0)], np.nan)


@njit(cache=True)
def r_big(d, w):
    n = len(d); y = np.full(n, np.nan)
    for i in range(w, n):
        s = 0.0; m = 0.0
        for j in range(i - w + 1, i + 1):
            s += abs(d[j]); m = d[j] if abs(d[j]) > abs(m) else m
        y[i] = m / s if s > 0 else 0.0
    return y


def features(b):
    c = b.c; x = np.log(c); d = np.diff(x, prepend=x[0]); f = {}; ms = lib.r_mean_std; lag = lib.lag; old = np.seterr(all="ignore")
    R = {n: rsi(b, n) for n in (2, 5, 14, 28, 56, 112, 224)}; r = R[14]; a = lib.atr(b)
    for n, v in R.items():
        f[f"rsi{n}"] = v
    m, s = ms(r, 250); f["pct250"] = lib.r_pct(r, 250); f["z250"] = (r - m) / s; f["ma_dist"] = r - ms(r, 14)[0]; f["ext"] = np.abs(r - 50)
    dr = r - lag(r, 1); v5 = r - lag(r, 5); f["vel1"], f["vel5"], f["acc"] = dr, v5, v5 - lag(v5, 5); f["slope20"] = lib.r_slope(r, 20)[0]
    f["rvol"] = ms(dr, 20)[1]; f["reff"] = np.abs(r - lag(r, 20)) / (ms(np.abs(dr), 20)[0] * 20 + 1e-9); f["ramp"] = lib.r_extreme(r, 50, 1.0)[0] - lib.r_extreme(r, 50, -1.0)[0]
    ok = np.isfinite(r); nz = np.nan_to_num(r, nan=50.); f["age_hi"], f["age_lo"] = runs(nz > 70), runs(nz < 30); up = nz > 50; f["age50"] = np.where(up, runs(up), -runs(~up))
    f["ncross"] = ms(np.r_[0., np.diff(up.astype(float)) != 0], 100)[0] * 100; sg = np.where(nz > 70, 1., np.where(nz < 30, -1., 0.)); la = pd.Series(np.where(sg != 0, sg, np.nan)).ffill().fillna(0).to_numpy(); f["since_x"] = la * runs(sg == 0)
    g, l = parts(b, 14); f["inten"] = np.log((g + l) / c); f["freq"] = ms((d > 0).astype(float), 14)[0]
    su, sd = ms(np.maximum(d, 0), 14)[0], ms(np.maximum(-d, 0), 14)[0]; nu, nd = f["freq"], ms((d < 0).astype(float), 14)[0]
    f["amp"] = np.where((nu > 0) & (nd > 0), np.log(np.maximum(su, 1e-12) / np.maximum(nu, .01)) - np.log(np.maximum(sd, 1e-12) / np.maximum(nd, .01)), 0.)
    f["vg"], f["vl"] = np.log((g + 1e-9) / (lag(g, 5) + 1e-9)), np.log((l + 1e-9) / (lag(l, 5) + 1e-9)); f["jump"] = r_big(d, 14)
    f["fs2_14"], f["fs14_56"] = R[2] - r, r - R[56]; E = np.stack([R[n] for n in (2, 5, 14, 28, 56, 112)]); f["ens"], f["ens_sd"] = E.mean(0), E.std(0); f["order"] = np.sign(np.diff(E, axis=0)).sum(0) * -1.
    if b.tf in HTF:
        f["htf"] = htf_rsi(b, HTF[b.tf]); f["htf_gap"] = r - f["htf"]
    sv = ms(d, 100)[1]; ps = lib.r_slope(x, 20)[0] / sv; rs = f["slope20"] / (ms(dr, 100)[1] + 1e-9); f["div20"] = ps - rs * (np.nanstd(ps[:b.n // 2]) / np.nanstd(rs[:b.n // 2]))
    C, K = pivots_div(c, r, a, 5, 3, 5, 60, 2.0, 0.25); f["div_cls"], f["div_hid"] = decay(C, 3), decay(K, 3)
    z = np.where(ok, r, 50.); st, ext, conf, px = lib.dc_state(z, 10.0); f["ph_age"] = st * (np.arange(b.n) - conf); f["ph_amp"] = np.where(st != 0, z - np.where(st > 0, px - 10, px + 10), 0)
    f["mom14"], f["mom2"] = (x - lag(x, 14)) / sv / 14 ** .5, (x - lag(x, 2)) / sv / 2 ** .5; hi, lo = lib.r_extreme(c, 50, 1.0)[0], lib.r_extreme(c, 50, -1.0)[0]; f["don50"] = np.where(hi > lo, (c - lo) / (hi - lo), .5)
    hh, ll = lib.r_extreme(b.h, 14, 1.0)[0], lib.r_extreme(b.l, 14, -1.0)[0]; f["stoch14"] = np.where(hh > ll, (c - ll) / (hh - ll), .5); f["ema50"] = (c - lib.smooth(c, 50, 2)) / a
    f["rv20"] = np.log(ms(d, 20)[1] + 1e-9); f["er20"] = np.abs(lib.er(c, 20)); f["adx14"] = lib.adx(b.h, b.l, c, 14)[0]; np.seterr(**old)
    for k in f:
        f[k] = np.where(ok, f[k], np.nan)
    return f, a
