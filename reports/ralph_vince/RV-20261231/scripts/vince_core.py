"""Данные, шесть замороженных правил, журнал сделок и дневные потоки. Решение на закрытии бара, сделка по следующему открытию."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import talib
import yaml
from numba import njit

AN = Path(os.environ["AN"])                                  # корень AlfaNadzor
WORK = Path(os.environ["RV_WORK"])
RUN = Path(__file__).resolve().parents[1]
TAB, RAW = RUN / "tables", RUN / "raw_results"
sys.path[:0] = [str(AN / "PSAR"), str(AN / "BB Cloud"), str(AN / "src")]
CFG = yaml.safe_load((RUN / "12_Research_Config.yaml").read_text("utf-8"))
SEED = CFG["seed"]
CORE, TRANSFER = CFG["data"]["core"], CFG["data"]["transfer"]
ALL = CORE + TRANSFER
SYS = list(CFG["systems"])
PAR = {k: tuple(v["params"].values()) for k, v in CFG["systems"].items()}
TF = {k: v["tf"] for k, v in CFG["systems"].items()}
STEP = json.loads((AN / "PSAR/chains.json").read_text("utf-8"))["steps"]
FEE = {k: v / 1e4 for k, v in CFG["costs"]["fee_bp"].items()}
Z = "Europe/Moscow"
OOS, FIN = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01")


def make(a):
    from psar_research import link, minutes
    raw = minutes(AN / "data/releases/quotes-2026-12-15", a)
    for tf, f in (("H1", "1h"), ("H4", "4h"), ("D1", "1D")):
        b = link(raw, a, f)
        v = raw.groupby(["secid", raw.begin.dt.floor(f)]).volume.sum()
        b["volume"] = v.reindex(pd.MultiIndex.from_arrays([b.secid, b.index])).to_numpy(float)
        b.to_pickle(WORK / f"bars_{a}_{tf}.pkl")
    return a, len(b)


class Bars:
    def __init__(self, a, tf, world=None):
        b = pd.read_pickle(WORK / f"bars_{a}_{tf}.pkl") if world is None else world
        self.a, self.tf, self.b, self.t = a, tf, b, b.index.tz_localize(None)
        self.o, self.h, self.l, self.c = (b["s_" + k].to_numpy(float) for k in ("open", "high", "low", "close"))
        self.raw, self.old = b.open.to_numpy(float), b.old_open.to_numpy(float)
        self.roll, self.v = b.roll.to_numpy(bool), b.volume.to_numpy(float)
        self.f = self.o / self.raw                            # цена ряда / цена контракта
        nxt = np.append(self.raw[1:], b.close.iloc[-1]); nr = np.append(self.roll[1:], False)
        self.move = np.where(nr, np.append(self.old[1:], np.nan), nxt) - self.raw   # ход открытие - открытие в цене контракта
        self.atr = talib.ATR(self.h, self.l, self.c, 14)
        self.day = self.t.normalize()


# ---------------------------------------------------------------- правила
@njit(cache=True)
def _hyst(d, k):
    y, p = np.zeros(len(d)), 0.0
    for t in range(len(d)):
        if d[t] > k:
            p = 1.0
        elif d[t] < -k:
            p = -1.0
        y[t] = p
    return y


@njit(cache=True)
def _don(cross, adx, fading):
    out, pos, fall = np.zeros(len(cross)), 0.0, 0
    for i in range(1, len(cross)):
        prev = pos
        if pos:
            fall = fall + 1 if adx[i] < adx[i - 1] else 0
            if fall >= fading or cross[i] == -pos:
                pos = 0.0
            if not pos and cross[i] != -prev:
                out[i] = 0.0
                continue
        if not pos and cross[i] and adx[i] == adx[i]:
            pos, fall = cross[i], 0
        out[i] = pos
    return out


def sma_first_ema(x, n):
    y = np.full(len(x), np.nan)
    if len(x) > n:
        y[n - 1:] = talib.EMA(x, n)[n - 1:]
    return y


def target(s, x, p):
    """Целевая позиция после закрытия бара для пяти правил без внутрибарного стопа."""
    c, k = x.c, s[:3]
    if k == "SAR":
        from psar_trend import target_position
        return target_position(pd.DataFrame(dict(high=x.h, low=x.l, close=c)), p[0], p[1], int(p[2]), p[3]).to_numpy()
    if k == "SMA":
        return np.nan_to_num(np.sign(c - talib.SMA(c, int(p[0]))))
    if k == "EMA":
        d = (sma_first_ema(c, int(p[0])) - sma_first_ema(c, int(p[1]))) / (x.atr * (p[1] / 14) ** .5)
        return _hyst(np.nan_to_num(d), p[2])
    if k == "DON":
        n = int(p[0]); up = talib.MAX(x.h, n); dn = talib.MIN(x.l, n)
        up, dn = np.append(np.nan, up[:-1]), np.append(np.nan, dn[:-1])
        cross = np.where(c > up, 1.0, np.where(c < dn, -1.0, 0.0))
        return _don(cross, talib.ADX(x.h, x.l, c, int(p[1])), int(p[2]))
    raise ValueError(s)


def bb_signal(x, p):
    n = int(p[0]); m, sd = talib.SMA(x.c, n), talib.STDDEV(x.c, n)
    with np.errstate(all="ignore"):
        z = np.where(sd > 1e-9 * x.c, (x.c - m) / sd, np.nan)
    w = np.append(np.nan, z[:-1]); k = p[1]
    return (((w < k) & (z >= k)).astype(float) - ((w > -k) & (z <= -k)).astype(float))


@njit(cache=True)
def _run_target(y, lag, o, h, l, move, roll, f, atr, last):
    """Сделки и поток баров. Строка: вход, выход, сторона, ход в цене контракта, сторон оплачено, риск, MFE, MAE, цена, роллов."""
    n = len(y); pos = np.zeros(n)
    for t in range(1 + lag, n):
        pos[t] = y[t - 1 - lag] if t < n - 1 else 0.0
    rows = []; flow = np.zeros(n); i = 1
    while i < n:
        s = pos[i]
        if s == 0 or not atr[i - 1] > 0:
            i += 1
            continue
        j = i; g = 0.0; up = dn = 0.0; sides = 2.0; risk = 3 * atr[i - 1] / f[i]; r = 0
        while j < n and pos[j] == s:
            if j > i and roll[j]:
                sides += 2; r += 1
            a, b = s * (h[j] - o[i]) / f[i], s * (l[j] - o[i]) / f[i]
            up = max(up, a, b); dn = min(dn, a, b)
            g += s * move[j]; flow[j] = s * move[j] / risk
            j += 1
        rows.append((float(i), float(min(j, n - 1)), s, g, sides, risk, up, dn, o[i] / f[i], float(r)))
        i = j
    return rows, flow


@njit(cache=True)
def _run_bb(sig, lag, hold, stop, gapfail, o, h, l, move, roll, f, atr, last):
    n = len(sig); rows = []; flow = np.zeros(n); free = 0
    for t in range(n - hold - 2 - lag):
        s = sig[t]
        if t < free or s == 0 or not atr[t] > 0:
            continue
        e = t + 1 + lag; level = o[e] - s * stop * atr[t]; g = 0.0; sides = 2.0; up = dn = 0.0; risk = 3 * atr[t] / f[e]; r = 0; j = e; k = 0; hit = False
        while k < hold:
            if j > e and roll[j]:
                sides += 2; r += 1
            touch = l[j] if s > 0 else h[j]
            hit = stop > 0 and s * (touch - level) <= 0
            a, b = s * (h[j] - o[e]) / f[e], s * (l[j] - o[e]) / f[e]
            if hit and not gapfail:
                gone = o[j] if s * (o[j] - level) <= 0 else level
                got = s * (gone - o[j]) / f[j]; dn = min(dn, s * (gone - o[e]) / f[e])
            else:
                got = s * move[j]; up = max(up, a, b); dn = min(dn, a, b)   # gapfail: стоп не исполнен, выход на следующем открытии
            g += got; flow[j] += got / risk; j += 1; k += 1
            if hit:
                break
        rows.append((float(e), float(j), s, g, sides, risk, up, dn, o[e] / f[e], float(r)))
        free = j - 1 if hit and not gapfail else j - 1
        if lag:
            free = max(free, j - 1 - lag)
    return rows, flow


COLS = ["i", "j", "side", "points", "sides", "risk", "mfe", "mae", "price", "rolls"]


def raw_trades(s, x, p=None, lag=0, gapfail=False):
    p = PAR[s] if p is None else p
    if s[:2] == "BB":
        return _run_bb(bb_signal(x, p), lag, int(p[2]), float(p[3]), gapfail, x.o, x.h, x.l, x.move, x.roll, x.f, x.atr, x.c[-1])
    return _run_target(target(s, x, p), lag, x.o, x.h, x.l, x.move, x.roll, x.f, x.atr, x.c[-1])


def side_cost(a, s, price, level="C"):
    """Издержки одной стороны в цене контракта."""
    st = STEP[a]
    if level == "A":
        return st + 1e-4 * price if s[:3] == "EMA" else 0 * price if s[:3] == "DON" else st + 0 * price
    return {"B": st + 0 * price, "C": st + FEE[a] * price, "D": 2 * (st + FEE[a] * price), "E": 3 * (st + FEE[a] * price)}[level]


def trades(s, a, p=None, level="C", x=None, **k):
    """Журнал и дневной поток в R после издержек."""
    x = x or Bars(a, TF[s]); rows, flow = raw_trades(s, x, p, **k); d = pd.DataFrame(np.array(rows).reshape(-1, 10), columns=COLS)
    i, j = d.i.astype(int).to_numpy(), d.j.astype(int).to_numpy(); c1 = side_cost(a, s, d.price.to_numpy(), level); cost = c1 * d.sides.to_numpy()
    d.insert(0, "asset", a); d.insert(0, "system", s); d["entry"], d["exit"] = x.t[i], x.t[np.minimum(j, len(x.t) - 1)]
    d["contract"] = x.b.secid.to_numpy()[i]; d["contract_out"] = x.b.secid.to_numpy()[np.maximum(j - 1, 0)]
    d["price_out"] = np.nan if not len(d) else np.where(x.roll[np.minimum(j, len(x.t) - 1)], x.old[np.minimum(j, len(x.t) - 1)], x.raw[np.minimum(j, len(x.t) - 1)])
    d["cost"] = cost; d["net"] = d.points - cost; d["pct"] = d.net / d.price; d["gross_pct"] = d.points / d.price
    d["R"] = d.net / d.risk; d["gross_R"] = d.points / d.risk; d["mfe_R"], d["mae_R"] = d.mfe / d.risk, d.mae / d.risk; d["risk_pct"] = d.risk / d.price; d["bars"] = d.j - d.i
    fl = flow.copy(); q = (c1 / d.risk).to_numpy()
    np.subtract.at(fl, i, q); np.subtract.at(fl, np.maximum(j - 1, i), q)       # сторона входа и выхода
    for ii, jj, qq in zip(i, j, q):
        m = np.flatnonzero(x.roll[ii + 1:jj]) + ii + 1
        if len(m):
            fl[m] -= 2 * qq
    day = pd.Series(fl, x.day).groupby(level=0).sum(); tid = np.full(len(fl), -1)
    for n, (ii, jj) in enumerate(zip(i, j)):
        tid[ii:max(jj, ii + 1)] = n
    m = tid >= 0; d["n"] = np.arange(len(d)); vol = pd.Series(x.v).rolling(20, min_periods=1).median().shift().to_numpy(); d["bar_volume"] = vol[i]
    day.attrs["parts"] = pd.DataFrame(dict(n=tid[m], day=x.day[m], R=fl[m])).groupby(["n", "day"], as_index=False).R.sum()   # вклад каждой сделки по дням
    return d, day


def job(k):
    return k, trades(*k)


def book(level="C", assets=ALL, systems=SYS):
    with ProcessPoolExecutor(4) as e:
        R = dict(e.map(job, [(s, a, None, level) for s in systems for a in assets]))
    return pd.concat([v[0] for v in R.values()], ignore_index=True), {k[:2]: v[1] for k, v in R.items()}


def weekday(s):
    """Торги выходного дня относятся к следующему понедельнику."""
    i = s.index + pd.to_timedelta(np.array([0, 0, 0, 0, 0, 2, 1])[s.index.dayofweek], unit="D")
    return s.groupby(i).sum()


def sharpe(x):
    x = np.asarray(x, float); sd = x.std(ddof=1)
    return float(x.mean() / sd * 252 ** .5) if sd > 0 else np.nan


def window(t, k):
    t = pd.DatetimeIndex(t)
    return {"IS": t < OOS, "OOS": (t >= OOS) & (t < FIN), "FINAL": t >= FIN, "2025-26": t >= OOS, "ALL": np.ones(len(t), bool)}[k]


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as e:
        print(list(e.map(make, ALL)))
    T, F = book()
    T.to_pickle(WORK / "trades.pkl"); pd.to_pickle(F, WORK / "flows.pkl")
    chk = T.groupby(["system", "asset"]).R.sum(); bad = max(abs(chk[k] - F[k].sum()) for k in F); print("сверка журнал/поток, R:", bad)
    print(T.pivot_table(index="system", columns="asset", values="R", aggfunc=["size", "mean"]).round(3).to_string())
