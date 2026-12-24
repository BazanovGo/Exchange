"""Данные, производные ATR, цели и нулевой рынок. Все признаки причинны: значение на баре t
использует только бары ≤ t (проверяется тестом усечения в test_atr.py)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
QUOTES = Path(os.environ.get("ATR_QUOTES", HERE / "quotes"))
WORK = Path(os.environ.get("ATR_WORK", HERE / "work"))
OOS, CTRL = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01")
INST = ("BR", "NG", "GOLD", "Si", "MXI", "UCNY", "TTF", "COFFEE")
CORE = INST[:6]            # есть история до 2025 года: на них строится IS
TRANSFER = INST[6:]        # торгуются только с 2025 года: перенос замороженных параметров
# Минимальный шаг цены; сверен с наименьшим приращением цен в самих котировках (results/data_audit.csv).
TICK = {"BR": 0.01, "NG": 0.001, "GOLD": 0.1, "Si": 1.0, "MXI": 0.05, "UCNY": 0.001, "TTF": 0.005, "COFFEE": 0.001}
MIN = {"M1": 1, "M5": 5, "M10": 10, "M15": 15, "H1": 60, "H4": 240, "D1": 1440}
HORIZONS = (1, 2, 3, 5, 10, 20, 50, 100)
PURGE = 100


@dataclass
class Bars:
    ticker: str
    tf: str
    t: pd.DatetimeIndex
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray
    raw: np.ndarray        # котировка закрытия без корректировки (для размера тика)
    roll: np.ndarray       # первый бар нового контракта

    @property
    def n(self):
        return len(self.c)

    @property
    def period(self) -> np.ndarray:
        """0 — IS, 1 — OOS, 2 — контроль; −1 — вычищенные бары у границ."""
        p = np.zeros(self.n, np.int8)
        a, b = np.searchsorted(self.t.values, [OOS.to_datetime64(), CTRL.to_datetime64()])
        p[a:], p[b:] = 1, 2
        for e in (a, b, self.n):
            p[max(0, e - (50 if self.tf == "D1" else PURGE)):e] = -1
        return p


MONTH = {m: i for i, m in enumerate("FGHJKMNQUVXZ", 1)}


def expiry_key(secid: str) -> int:
    """Порядок экспираций по коду: BRH5_2015 → 201503, BRZ6 → 202612 (без суффикса — годы 2019–2028)."""
    code, _, year = secid.partition("_")
    y = int(year) if year else 2019 + (int(code[-1]) - 9) % 10
    return y * 100 + MONTH[code[-2]]


def load_contracts(ticker: str) -> dict[str, pd.DataFrame]:
    out = {}
    # Коды SiH8 и BRF8 биржа в 2018 году разделила: до конца 2017 их сделки лежат под старым кодом
    # в alias_fragments. Без них ролл декабря 2017 перескакивает на далёкий неликвидный контракт.
    alias = {f"{a}_2018": QUOTES / "x" / "alias_fragments" / "group1" / "alias_fragments" / a for a in ("SiH8", "BRF8")}
    for d in (QUOTES / "x" / ticker / "group1" / ticker).iterdir():
        fs = sorted(d.glob("part*.parquet"))
        if not fs:
            continue
        if d.name in alias:
            fs += sorted(alias[d.name].glob("20*.parquet"))
        x = pd.concat([pd.read_parquet(f, columns=["begin", "open", "high", "low", "close", "volume"]) for f in fs])
        x["begin"] = pd.to_datetime(x["begin"])
        x = x.sort_values("begin").drop_duplicates("begin").set_index("begin")
        x = x[x.index.dayofweek < 5]
        if len(x):
            out[d.name] = x
    return dict(sorted(out.items(), key=lambda kv: expiry_key(kv[0])))


def roll_schedule(con: dict[str, pd.DataFrame]) -> tuple[pd.Series, list]:
    """Активный контракт на каждый день. Переход, если два прошлых дня подряд объём более дальнего
    контракта выше, либо за день до последнего дня обращения. Решение дня d использует только дни < d."""
    names = list(con)
    vol = pd.DataFrame({k: x.volume.groupby(x.index.normalize()).sum() for k, x in con.items()}).sort_index().fillna(0)
    days = vol.index; last = {k: con[k].index[-1].normalize() for k in names}; end = days[-1]
    cur = int(np.argmax(vol.iloc[0].to_numpy())); act = []
    V = vol[names].to_numpy()
    for i, d in enumerate(days):
        # d — первый день, когда активный контракт уже в последнем дне обращения (дата известна заранее)
        while cur + 1 < len(names):
            nxt = cur + 1 + int(np.argmax(V[max(0, i - 2):max(i, 1), cur + 1:].sum(0)))
            by_vol = i >= 2 and V[i - 1, nxt] > V[i - 1, cur] and V[i - 2, nxt] > V[i - 2, cur]
            expiring = last[names[cur]] <= d and last[names[cur]] < end
            if by_vol:
                cur = nxt
            elif expiring:
                cur = nxt if V[max(0, i - 2):max(i, 1), nxt].sum() > 0 else cur + 1
            else:
                break
        act.append(names[cur])
    return pd.Series(act, index=days), names


def load_1m(ticker: str) -> pd.DataFrame:
    """Непрерывный минутный ряд, скорректированный назад отношением цен двух контрактов в одни и те же
    минуты последнего дня перед роллом (медиана последних 60 общих минут)."""
    con = load_contracts(ticker); act, _ = roll_schedule(con)
    seg = (act != act.shift()).cumsum(); parts = []; ratios = []; prev = None; info = []
    for _, g in act.groupby(seg):
        k = g.iloc[0]; x = con[k]
        x = x[(x.index >= g.index[0]) & (x.index < g.index[-1] + pd.Timedelta(days=1))]
        if not len(x):
            continue
        if prev is not None:
            a, b = con[prev].close, con[k].close
            j = pd.concat([a, b], axis=1, join="inner").loc[:x.index[0] - pd.Timedelta(minutes=1)].iloc[-60:]
            common = len(j) > 0 and (x.index[0] - j.index[-1]).days < 7
            q = float((j.iloc[:, 1] / j.iloc[:, 0]).median()) if common else float(x.open.iloc[0] / parts[-1].close.iloc[-1])
            ratios.append(q); info.append((x.index[0], prev, k, q, len(j) if common else 0))
        x = x.copy(); x["roll"] = False
        if prev is not None:
            x.iloc[0, x.columns.get_loc("roll")] = True
        parts.append(x); prev = k
    f = np.r_[np.cumprod(np.array(ratios)[::-1])[::-1], 1.0] if ratios else np.ones(1)
    for x, q in zip(parts, f):
        x["raw"] = x.close
        x[["open", "high", "low", "close"]] *= q
    d = pd.concat(parts)
    d.attrs["rolls"] = [(str(t), a, b, q, n) for t, a, b, q, n in info]
    WORK.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(info, columns=["t", "old", "new", "ratio", "common_minutes"]).to_csv(WORK / f"{ticker}_rolls.csv", index=False)
    return d


def load(ticker: str, tf: str, cache: Path | None = None) -> Bars:
    cache = Path(cache or WORK)
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"{ticker}_{tf}.parquet"
    if not f.exists():
        f1 = cache / f"{ticker}_M1.parquet"
        d = pd.read_parquet(f1) if f1.exists() else load_1m(ticker)
        if tf != "M1":
            key = d.index.floor(f"{MIN[tf]}min") if tf != "D1" else d.index.normalize()
            d = d.groupby(key).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                   close=("close", "last"), volume=("volume", "sum"), raw=("raw", "last"),
                                   roll=("roll", "max"))
        tmp = f.with_suffix(f".{os.getpid()}.tmp")
        d.attrs = {}
        d.to_parquet(tmp)
        tmp.replace(f)
    d = pd.read_parquet(f)
    a = [d[k].to_numpy(np.float64) for k in ("open", "high", "low", "close", "volume", "raw")]
    return Bars(ticker, tf, pd.DatetimeIndex(d.index), *a, d.roll.to_numpy(bool))


# ------------------------------------------------------------------ нулевой рынок
def mirror(b: Bars, rng) -> Bars:
    """Зеркальный нулевой рынок: лог-приращения O, H, L, C от прошлого C умножаются на случайный знак."""
    pc = np.r_[b.o[0], b.c[:-1]]
    s = rng.choice([-1.0, 1.0], b.n)
    ro, rh, rl, rc = (np.log(x / pc) * s for x in (b.o, b.h, b.l, b.c))
    hi, lo = np.maximum(rh, rl), np.minimum(rh, rl)
    lc = np.cumsum(rc) + np.log(pc[0])
    lp = np.r_[np.log(pc[0]), lc[:-1]]
    return Bars(b.ticker, b.tf, b.t, np.exp(lp + ro), np.exp(lp + hi), np.exp(lp + lo), np.exp(lc), b.v, b.raw, b.roll)


# ------------------------------------------------------------------ скользящие операции
@njit(cache=True)
def true_range(h, l, c):
    n = len(c); tr = np.empty(n); tr[0] = h[0] - l[0]
    for i in range(1, n):
        tr[i] = max(h[i], c[i - 1]) - min(l[i], c[i - 1])
    return tr


@njit(cache=True)
def smooth(x, p, kind):
    """kind: 0 Wilder, 1 SMA, 2 EMA, 3 WMA. До накопления p значений — NaN."""
    n = len(x); y = np.full(n, np.nan); s = 0
    while s < n and np.isnan(x[s]):
        s += 1
    if n - s < p:
        return y
    if kind in (0, 2):
        a = 1.0 / p if kind == 0 else 2.0 / (p + 1)
        m = x[s:s + p].mean(); y[s + p - 1] = m
        for i in range(s + p, n):
            m += a * (x[i] - m); y[i] = m
    elif kind == 1:
        q = x[s:s + p].sum(); y[s + p - 1] = q / p
        for i in range(s + p, n):
            q += x[i] - x[i - p]; y[i] = q / p
    else:
        d = p * (p + 1) / 2
        q = x[s:s + p].sum(); w = 0.0
        for j in range(p):
            w += (j + 1) * x[s + j]
        y[s + p - 1] = w / d
        for i in range(s + p, n):
            w += p * x[i] - q; q += x[i] - x[i - p]; y[i] = w / d
    return y


@njit(cache=True)
def r_mean_std(x, w):
    n = len(x); m = np.full(n, np.nan); sd = np.full(n, np.nan)
    s = 0.0; q = 0.0; k = 0
    for i in range(n):
        if x[i] == x[i]:
            s += x[i]; q += x[i] * x[i]; k += 1
        if i >= w and x[i - w] == x[i - w]:
            s -= x[i - w]; q -= x[i - w] ** 2; k -= 1
        if k == w:
            m[i] = s / w; sd[i] = np.sqrt(max(q / w - m[i] ** 2, 0.0))
    return m, sd


@njit(cache=True, parallel=True)
def r_pct(x, w):
    """Доля последних w значений (включая текущее) не выше текущего, %."""
    n = len(x); y = np.full(n, np.nan)
    for i in prange(w - 1, n):
        if x[i] == x[i] and x[i - w + 1] == x[i - w + 1]:
            k = 0
            for j in range(i - w + 1, i + 1):
                k += x[j] <= x[i]
            y[i] = 100.0 * k / w
    return y


@njit(cache=True, parallel=True)
def r_extreme(x, w, sign):
    """Скользящий максимум sign*x и число баров после него."""
    n = len(x); y = np.full(n, np.nan); a = np.full(n, np.nan)
    for i in prange(w - 1, n):
        if x[i - w + 1] == x[i - w + 1]:
            b = -np.inf; k = i
            for j in range(i - w + 1, i + 1):
                if sign * x[j] >= b:
                    b = sign * x[j]; k = j
            y[i] = sign * b; a[i] = i - k
    return y, a


@njit(cache=True, parallel=True)
def r_slope(x, w):
    """Наклон линейной регрессии x на время и его t-статистика."""
    n = len(x); b = np.full(n, np.nan); t = np.full(n, np.nan)
    mt = (w - 1) / 2; sxx = w * (w * w - 1) / 12
    for i in prange(w - 1, n):
        if x[i - w + 1] != x[i - w + 1]:
            continue
        m = 0.0
        for j in range(w):
            m += x[i - w + 1 + j]
        m /= w; sxy = 0.0; syy = 0.0
        for j in range(w):
            d = x[i - w + 1 + j] - m
            sxy += (j - mt) * d; syy += d * d
        b[i] = sxy / sxx; e = max(syy - sxy * sxy / sxx, 1e-300)
        t[i] = b[i] / np.sqrt(e / (w - 2) / sxx)
    return b, t


@njit(cache=True, parallel=True)
def r_corr(x, y, w):
    n = len(x); r = np.full(n, np.nan)
    for i in prange(w - 1, n):
        a = x[i - w + 1:i + 1]; b = y[i - w + 1:i + 1]
        if np.isnan(a[0]) or np.isnan(b[0]):
            continue
        ma = a.mean(); mb = b.mean()
        sab = ((a - ma) * (b - mb)).sum(); sa = ((a - ma) ** 2).sum(); sb = ((b - mb) ** 2).sum()
        if sa > 0 and sb > 0:
            r[i] = sab / np.sqrt(sa * sb)
    return r


@njit(cache=True)
def runs_of(up):
    """Знаковая длина текущей серии: +k — k баров подряд up, −k — k баров подряд не up."""
    n = len(up); y = np.zeros(n); k = 0
    for i in range(n):
        k = (k + 1 if k > 0 else 1) if up[i] else (k - 1 if k < 0 else -1)
        y[i] = k
    return y


@njit(cache=True)
def slot_season(tr, slot, a):
    """TR относительно экспоненциального среднего TR в ту же минуту суток за прошлые дни."""
    n = len(tr); m = np.full(1440, np.nan); y = np.full(n, np.nan)
    for i in range(n):
        s = slot[i]
        if m[s] == m[s]:
            y[i] = tr[i] / m[s] if m[s] > 0 else 1.0
            m[s] += a * (tr[i] - m[s])
        else:
            m[s] = tr[i]; y[i] = 1.0
    return y


def lag(x, k):
    y = np.full(len(x), np.nan)
    if k < len(x):
        y[k:] = x[:-k] if k else x
    return y


def er(c, w):
    """Коэффициент эффективности Кауфмана по лог-ценам закрытия (со знаком)."""
    x = np.log(c); d = np.abs(np.diff(x, prepend=x[0]))
    s = r_mean_std(d, w)[0] * w
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s > 0, (x - lag(x, w)) / s, 0.0) + 0 * s


def atr(b: Bars, p=14, kind=0):
    return smooth(true_range(b.h, b.l, b.c), p, kind)


def er_null(b: Bars) -> tuple[float, float]:
    """20-й и 80-й перцентили |ER20| на зеркальном рынке: ниже — флет, выше — тренд. Кэшируются по ряду."""
    f = WORK / f"ernull_{b.ticker}_{b.tf}.csv"
    if not f.exists():
        rng = np.random.default_rng(11)
        q = np.nanmean([np.nanquantile(np.abs(er(mirror(b, rng).c, 20)), [.2, .8]) for _ in range(1 if b.n > 1e5 else 20)], 0)
        np.savetxt(f, q)
    return tuple(np.loadtxt(f))


@njit(cache=True)
def adx(h, l, c, p):
    n = len(c); a = 1.0 / p; trs = 0.0; ps = 0.0; ms = 0.0; x = 0.0; y = np.full(n, np.nan); d = np.full(n, np.nan)
    for i in range(1, n):
        u = h[i] - h[i - 1]; w = l[i - 1] - l[i]
        pd_ = u if (u > w and u > 0) else 0.0; md = w if (w > u and w > 0) else 0.0
        tr = max(h[i], c[i - 1]) - min(l[i], c[i - 1])
        trs += a * (tr - trs); ps += a * (pd_ - ps); ms += a * (md - ms)
        s = ps + ms; dx = abs(ps - ms) / s if s > 0 else 0.0
        x += a * (dx - x)
        if i > 5 * p:
            y[i] = 100 * x; d[i] = (ps - ms) / trs if trs > 0 else 0.0
    return y, d


@njit(cache=True)
def day_vwap(day, h, l, c, v):
    n = len(c); y = np.empty(n); a = 0.0; b = 0.0
    for i in range(n):
        if i == 0 or day[i] != day[i - 1]:
            a = 0.0; b = 0.0
        p = (h[i] + l[i] + c[i]) / 3; a += p * v[i]; b += v[i]
        y[i] = a / b if b > 0 else c[i]
    return y


# ------------------------------------------------------------------ признаки
ATR_FEATURES = {
    "atr_abs": "ATR(14), лог уровня цены-единиц", "natr": "ln(ATR14/C)", "atr_pct250": "перцентиль ATR14 за 250 баров",
    "atr_z100": "z-оценка ln ATR14 за 100 баров", "fs_5_50": "ln(ATR5/ATR50)", "fs_14_100": "ln(ATR14/ATR100)",
    "roc5": "скорость: ln ATR14[t]/ATR14[t−5]", "roc20": "скорость: ln ATR14[t]/ATR14[t−20]",
    "accel": "ускорение: roc5[t] − roc5[t−5]", "slope20": "наклон регрессии ln ATR14 за 20",
    "slope_t20": "t-статистика наклона ln ATR14 за 20", "cross_age": "баров после пересечения ATR5×ATR50 (со знаком)",
    "since_max": "баров после максимума ATR14 за 50", "since_min": "баров после минимума ATR14 за 50",
    "run_len": "длина серии роста/снижения ATR14 (со знаком)", "compress": "ATR14 / max ATR14 за 100",
    "expand": "ATR14 / min ATR14 за 100", "sq_dur": "баров подряд с перцентилем ATR < 20",
    "corr_pa": "корреляция C и ATR14 за 20 (дивергенция)", "corr_abs": "корреляция хода по тренду и ATR за 20",
    "tr_ac1": "автокорреляция ln TR, лаг 1, за 50", "dist_atr": "|C−C[t−20]| / ATR14",
    "ema_dist": "|C−EMA50| / ATR14", "dir_eff": "|C−C[t−20]| / ΣTR за 20", "mtf": "ln(размах 12 баров / (ATR·√12)), ср. 14",
    "asym": "|ln(TR растущих / TR падающих баров)| за 50", "asym_tr": "то же со знаком по тренду 20",
    "shock": "TR[t] / ATR14[t−1]", "body": "Σ|C−O| / ΣTR за 14", "volvol": "ст. откл. Δln ATR14 за 50",
    "season": "ln ATR14 сезонно очищенного TR", "season_fs": "ln(ATR5/ATR50) сезонно очищенного TR",
    "atr_rv": "ln(ATR14 / ст. откл. доходностей за 14)", "climax": "перцентиль ATR × |ход 20| / ATR",
}
BASE_FEATURES = {
    "rv20": "ln ст. откл. лог-доходностей за 20", "rv100": "ln ст. откл. лог-доходностей за 100",
    "er20": "|ER| за 20", "er100": "|ER| за 100", "adx14": "ADX(14)", "don_pos": "положение в канале Дончиана 50 по тренду",
    "vwap_d": "|C−VWAP дня| / σ100", "hurst": "Hurst по дисперсиям 1/16 баров за 256", "tod": "минута суток",
}


def features(b: Bars) -> pd.DataFrame:
    n = b.n; c = b.c; x = np.log(c); r = np.diff(x, prepend=x[0]); f = {}
    tr = true_range(b.h, b.l, c)
    A = {p: smooth(tr, p, 0) for p in (5, 14, 50, 100)}
    a = np.maximum(A[14], 1e-12); la = np.log(a)
    with np.errstate(invalid="ignore", divide="ignore"):
        sgn = np.sign(x - lag(x, 20))
        f["atr_abs"] = la
        f["natr"] = np.log(a / c)
        lna = f["natr"]
        f["atr_pct250"] = r_pct(lna, 250)
        m, s = r_mean_std(lna, 100); f["atr_z100"] = (lna - m) / s
        f["fs_5_50"] = np.log(A[5] / A[50]); f["fs_14_100"] = np.log(a / A[100])
        f["roc5"] = la - lag(la, 5); f["roc20"] = la - lag(la, 20)
        f["accel"] = f["roc5"] - lag(f["roc5"], 5)
        f["slope20"], f["slope_t20"] = r_slope(la, 20)
        f["cross_age"] = runs_of(A[5] > A[50])
        mx, f["since_max"] = r_extreme(la, 50, 1.0); mn, f["since_min"] = r_extreme(la, 50, -1.0)
        f["run_len"] = runs_of(a > lag(a, 1))
        f["compress"] = la - r_extreme(la, 100, 1.0)[0]; f["expand"] = la - r_extreme(la, 100, -1.0)[0]
        f["sq_dur"] = np.maximum(runs_of(f["atr_pct250"] < 20), 0)
        f["corr_pa"] = r_corr(x, la, 20); f["corr_abs"] = f["corr_pa"] * sgn
        lt = np.log(np.maximum(tr, c * 1e-6)); f["tr_ac1"] = r_corr(lt, lag(lt, 1), 50)
        f["dist_atr"] = np.abs(c - lag(c, 20)) / a
        f["ema_dist"] = np.abs(c - smooth(c, 50, 2)) / a
        f["dir_eff"] = np.abs(c - lag(c, 20)) / (r_mean_std(tr, 20)[0] * 20)
        rg = r_extreme(b.h, 12, 1.0)[0] - r_extreme(b.l, 12, -1.0)[0]
        q = np.zeros(n)
        for j in range(14):
            q += lag(rg, 12 * j) if j else rg
        f["mtf"] = np.log(q / 14 / (smooth(tr, 168, 1) * np.sqrt(12)))
        up = np.where(r > 0, tr, 0.0); dn = np.where(r < 0, tr, 0.0)
        nu, nd = r_mean_std((r > 0) * 1.0, 50)[0], r_mean_std((r < 0) * 1.0, 50)[0]
        asy = np.log(np.maximum(r_mean_std(up, 50)[0] / nu, 1e-12) / np.maximum(r_mean_std(dn, 50)[0] / nd, 1e-12))
        asy = np.where(np.isfinite(asy), asy, 0.0) + 0 * nu
        f["asym"] = np.abs(asy); f["asym_tr"] = asy * sgn
        f["shock"] = tr / lag(a, 1)
        f["body"] = r_mean_std(np.abs(c - b.o), 14)[0] / np.maximum(r_mean_std(tr, 14)[0], 1e-12)
        f["volvol"] = r_mean_std(la - lag(la, 1), 50)[1]
        if b.tf == "D1":
            slot = np.asarray(b.t.dayofweek, np.int64)
        else:
            slot = np.asarray(b.t.hour * 60 + b.t.minute, np.int64)
        ts = slot_season(tr / c, slot, 0.05)
        f["season"] = np.log(np.maximum(smooth(ts, 14, 0), 1e-6))
        f["season_fs"] = np.log(np.maximum(smooth(ts, 5, 0), 1e-6) / np.maximum(smooth(ts, 50, 0), 1e-6))
        s14 = r_mean_std(r, 14)[1]; f["atr_rv"] = np.log(a / c / np.maximum(s14, 1e-7))
        f["climax"] = f["atr_pct250"] / 100 * f["dist_atr"]
        # базовые признаки, не использующие ATR
        s20, s100 = r_mean_std(r, 20)[1], r_mean_std(r, 100)[1]
        f["rv20"] = np.log(np.maximum(s20, 1e-7)); f["rv100"] = np.log(np.maximum(s100, 1e-7))
        f["er20"] = np.abs(er(c, 20)); f["er100"] = np.abs(er(c, 100))
        f["adx14"] = adx(b.h, b.l, c, 14)[0]
        hi, lo = r_extreme(b.h, 50, 1.0)[0], r_extreme(b.l, 50, -1.0)[0]
        f["don_pos"] = np.where(hi > lo, (2 * c - hi - lo) / np.maximum(hi - lo, 1e-12), 0) * sgn + 0 * hi
        day = np.asarray(b.t.normalize().asi8 // 86_400_000_000_000)
        f["vwap_d"] = np.abs(np.log(c / day_vwap(day, b.h, b.l, c, b.v))) / np.maximum(s100, 1e-7)
        v1 = r_mean_std(r, 256)[1]; v16 = r_mean_std(x - lag(x, 16), 256)[1]
        f["hurst"] = np.log(np.maximum(v16, 1e-9) / np.maximum(v1, 1e-9)) / np.log(16)
        f["tod"] = slot.astype(float)
    d = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in f.items()}, index=b.t)
    return d.replace([np.inf, -np.inf], np.nan)


# ------------------------------------------------------------------ будущие исходы
@njit(cache=True, parallel=True)
def forward(h, l, c, hor):
    """ret, rv, |ER|, MFE вверх, MFE вниз на каждом горизонте (лог-единицы)."""
    n = len(c); H = len(hor); out = np.full((5, H, n), np.nan, np.float32); mh = hor[-1]
    x = np.log(c); lh = np.log(h); ll = np.log(l)
    for i in prange(n):
        q = 0.0; s = 0.0; u = 0.0; d = 0.0; k = 0
        for j in range(1, mh + 1):
            if i + j >= n:
                break
            r = x[i + j] - x[i + j - 1]; q += r * r; s += abs(r)
            u = max(u, lh[i + j] - x[i]); d = max(d, x[i] - ll[i + j])
            if j == hor[k]:
                e = x[i + j] - x[i]
                out[0, k, i] = e; out[1, k, i] = np.sqrt(q / j); out[2, k, i] = abs(e) / s if s > 0 else 0.0
                out[3, k, i] = u; out[4, k, i] = d; k += 1
    return out


@njit(cache=True, parallel=True)
def first_touch(h, l, c, a, ks, H):
    """Бар первого касания +k·a и −k·a в пределах H баров (0 — не достигнут)."""
    n = len(c); K = len(ks); up = np.zeros((K, n), np.int16); dn = np.zeros((K, n), np.int16)
    for i in prange(n):
        if a[i] != a[i] or i + H >= n:
            up[:, i] = -1; dn[:, i] = -1; continue
        ku = 0; kd = 0
        for j in range(1, H + 1):
            while ku < K and h[i + j] >= c[i] + ks[ku] * a[i]:
                up[ku, i] = j; ku += 1
            while kd < K and l[i + j] <= c[i] - ks[kd] * a[i]:
                dn[kd, i] = j; kd += 1
            if ku == K and kd == K:
                break
    return up, dn


@njit(cache=True, parallel=True)
def race(c, sgn, bp, bm, H):
    """Гонка барьеров по ценам закрытия от бара i: +1 — ход bp по направлению sgn раньше, −1 — bm против, 0 — тайм-аут.
    Также итоговый лог-ход: для мартингала его среднее равно нулю независимо от волатильности."""
    n = len(c); y = np.zeros(n, np.int8); g = np.full(n, np.nan); T = np.zeros(n, np.int32); x = np.log(c)
    for i in prange(n):
        if sgn[i] == 0 or i + H >= n or bp[i] != bp[i]:
            y[i] = 9; continue
        for j in range(1, H + 1):
            m = sgn[i] * (x[i + j] - x[i]); g[i] = m; T[i] = j
            if m >= bp[i]:
                y[i] = 1; break
            if m <= -bm[i]:
                y[i] = -1; break
    return y, g, T


@njit(cache=True)
def dc_state(x, th):
    """Направленные изменения: направление тренда, экстремум, бар подтверждения (причинно).
    Тренд сменяется, когда цена закрытия откатила от экстремума на th."""
    n = len(x); d = np.zeros(n, np.int8); ext = np.empty(n); conf = np.zeros(n, np.int64); px = np.empty(n)
    s = 1; e = x[0]; k = 0; p = x[0]
    for i in range(n):
        if s * (x[i] - e) > 0:
            e = x[i]
        elif s * (e - x[i]) >= th:
            s = -s; e = x[i]; k = i; p = x[i]
        d[i] = s if k > 0 else 0; ext[i] = e; conf[i] = k; px[i] = p
    return d, ext, conf, px


# ------------------------------------------------------------------ статистика
def nw_t(x, L=2):
    """t среднего с поправкой Ньюи–Уэста; NaN по оси 0 пропускаются."""
    x = np.asarray(x, float)
    x = x[:, None] if x.ndim == 1 else x
    ok = np.isfinite(x); T = ok.sum(0)
    m = np.where(ok, x, 0).sum(0) / np.maximum(T, 1); e = np.where(ok, x - m, 0.0)
    g = (e * e).sum(0)
    for k in range(1, min(L, len(x) - 1) + 1):
        g = g + 2 * (1 - k / (L + 1)) * (e[k:] * e[:-k]).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.sqrt(np.maximum(g, 1e-30)) / T
        return m, se, np.where(T > 2, m / se, np.nan)


def fdr_by(p, dep=True):
    """Скорректированные p: Бенджамини–Йекутиели (любая зависимость) или Бенджамини–Хохберга."""
    p = np.asarray(p, float); q = np.full(len(p), np.nan); ok = np.isfinite(p); z = p[ok]; m = len(z)
    if not m:
        return q
    o = np.argsort(z); f = np.sum(1 / np.arange(1, m + 1)) if dep else 1.0
    adj = np.minimum.accumulate((z[o] * m * f / np.arange(1, m + 1))[::-1])[::-1]
    r = np.empty(m); r[o] = np.minimum(adj, 1); q[ok] = r
    return q


def day_boot(num, den, day, B=1000, block=5, seed=0):
    """Доверительный интервал отношения сумм num/den: стационарный бутстрэп по дням."""
    u, inv = np.unique(day, return_inverse=True); D = len(u)
    a, b = np.bincount(inv, num, D), np.bincount(inv, den, D)
    rng = np.random.default_rng(seed); out = np.empty(B)
    for k in range(B):
        st = rng.random(D) < 1 / block; st[0] = True
        s = rng.integers(0, D, D); g = np.maximum.accumulate(np.where(st, np.arange(D), 0))
        i = (s[g] + np.arange(D) - g) % D
        out[k] = a[i].sum() / max(b[i].sum(), 1e-12)
    return out
