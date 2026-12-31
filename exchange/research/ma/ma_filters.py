"""Что улучшает систему: фильтры, выходы и размер на каноническом наборе EMA. Эффект — прирост портфеля всего набора, а не лучшей точки.

Масштаб стопов и полос — ATR(14)·√(S/14): столько цена обычно проходит за время порядка периода медленной линии."""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

from ma_core import ACT, CANON, RES, SG, TFS, WIN, hold_sign, lib, ma, pnl, portfolio, sharpe, tstat


@njit(cache=True)
def machine(sig, gl, gs, c, l, h, u, f, trail, stop, tp, tmax, pull):
    """Позиция по стороне sig (±1, 0) с разрешением входа gl/gs. Выход — смена sig, стоп, трейлинг, цель или срок;
    после такого выхода новый вход только на новом сигнале. pull — вход после касания быстрой линии."""
    n = len(c); y = np.zeros(n); p = 0.; e = 0.; b = 0.; w = 0.; k = 0; last = 0.; done = False; touched = False
    for t in range(n):
        s = sig[t]
        if s != last:
            p = 0.; done = False; touched = False; last = s
        elif s != 0 and not touched and ((s > 0 and l[t] <= f[t]) or (s < 0 and h[t] >= f[t])):
            touched = True
        if p != 0:
            k += 1; b = max(b, p * c[t])
            if p * (c[t] - e) < -stop * w or p * c[t] < b - trail * w or p * (c[t] - e) > tp * w or k >= tmax:
                p = 0.; done = True
        elif s != 0 and not done and (gl[t] if s > 0 else gs[t]) and (touched or not pull):
            p = s; e = c[t]; b = p * c[t]; w = u[t]; k = 0
        y[t] = p
    return y


@njit(cache=True)
def hyst(d, k, flat):
    """Полоса: вход при |d| > k; flat — выход при возврате к нулю, иначе удержание до противоположного края."""
    y = np.zeros(len(d)); p = 0.
    for t in range(len(d)):
        if d[t] > k:
            p = 1.
        elif d[t] < -k:
            p = -1.
        elif d[t] != d[t] or (flat and p * d[t] <= 0):
            p = 0.
        y[t] = p
    return y


@njit(cache=True)
def confirm(s, m):
    """Смена стороны принимается, если новая сторона держится m баров подряд."""
    y = np.zeros(len(s)); p = 0.; k = 0
    for t in range(len(s)):
        k = k + 1 if t and s[t] == s[t - 1] else 1
        if k >= m:
            p = s[t]
        y[t] = p
    return y


INF = 1e9
FR = {.25: "¼", .5: "½", 1: "1", 2: "2"}
NAMES = {"base": ("база", "без фильтров"), **{f"band{k}": ("мёртвая зона", f"{FR[k]} шага, всегда в рынке") for k in (.25, .5, 1)}, **{f"flat{k}": ("мёртвая зона", f"{FR[k]} шага, выход у линии") for k in (.25, .5, 1)},
         **{f"conf{m}": ("подтверждение", f"{m} бара подряд" if m < 5 else f"{m} баров подряд") for m in (2, 3, 5, 10)}, "price": ("фильтр входа", "цена за обеими линиями"), "slope": ("фильтр входа", "наклон медленной линии"),
         "regime": ("фильтр входа", "третья линия, период 4S"), "er": ("фильтр входа", "ER выше медианы IS"), "adx": ("фильтр входа", "ADX(14) > 25"), "atr": ("фильтр входа", "ATR(14) > ATR(100)"), "vol": ("фильтр входа", "объём выше среднего"), "pull": ("фильтр входа", "вход на откате к быстрой линии"),
         **{f"trail{k}": ("выход", f"трейлинг {k} шага") for k in (1, 2, 3)}, **{f"stop{k}": ("выход", f"стоп {FR[k]} шага") for k in (.5, 1, 2)}, **{f"tp{k}": ("выход", f"цель {k} шага") for k in (1, 2, 4)}, "fast": ("выход", "цена пересекла быструю линию"), "time": ("выход", "срок S баров"),
         "volt": ("размер", "обратно ATR"), "strength": ("размер", "по силе тренда"), "long": ("сторона", "только Long"), "short": ("сторона", "только Short")}


def context(b):
    a = lib.atr(b, 14); m = b.t < lib.OOS; m = m if m.sum() > 200 else np.ones(b.n, bool); q = a / b.c
    return dict(a=a, adx=np.nan_to_num(lib.adx(b.h, b.l, b.c, 14)[0] if isinstance(lib.adx(b.h, b.l, b.c, 14), tuple) else lib.adx(b.h, b.l, b.c, 14)), a100=lib.atr(b, 100), v=lib.smooth(b.v, 100, 1), is_=m, q=np.clip(np.nanmedian(q[m]) / np.maximum(q, 1e-9), .2, 3))


def variants(b, x, f, s, only=None):
    F, S = ma(b, f, "EMA"), ma(b, s, "EMA"); sig = hold_sign(F - S); u = x["a"] * (s / 14) ** .5; d = (F - S) / u; yes = np.ones(b.n, bool)
    def go(sg=sig, gl=yes, gs=yes, trail=INF, stop=INF, tp=INF, tmax=10**9, pull=False):
        return machine(sg, gl, gs, b.c, b.l, b.h, np.nan_to_num(u, nan=INF), F, trail, stop, tp, tmax, pull)
    out = {}
    for k in NAMES:
        if only and k not in only:
            continue
        v = float("".join(ch for ch in k if ch in ".0123456789") or 0)
        if k == "base": y = sig
        elif k.startswith("band"): y = hyst(d, v, False)
        elif k.startswith("flat"): y = hyst(d, v, True)
        elif k.startswith("conf"): y = confirm(sig, int(v))
        elif k == "price": y = go(gl=(b.c > F) & (b.c > S), gs=(b.c < F) & (b.c < S))
        elif k == "slope": z = S - lib.lag(S, max(s // 10, 1)); y = go(gl=z > 0, gs=z < 0)
        elif k == "regime": z = b.c - ma(b, 4 * s, "EMA"); y = go(gl=z > 0, gs=z < 0)
        elif k == "er": z = lib.er(b.c, s); g = z > np.nanmedian(z[x["is_"]]); y = go(gl=g, gs=g)
        elif k == "adx": g = x["adx"] > 25; y = go(gl=g, gs=g)
        elif k == "atr": g = x["a"] > x["a100"]; y = go(gl=g, gs=g)
        elif k == "vol": g = b.v > x["v"]; y = go(gl=g, gs=g)
        elif k == "pull": y = go(pull=True)
        elif k.startswith("trail"): y = go(trail=v)
        elif k.startswith("stop"): y = go(stop=v)
        elif k.startswith("tp"): y = go(tp=v)
        elif k == "fast": y = np.where((b.c - F) * sig >= 0, sig, 0.) if f > 1 else sig
        elif k == "time": y = go(tmax=s)
        elif k == "volt": y = weekly(sig * x["q"], sig)
        elif k == "strength": y = np.round(np.clip(np.nan_to_num(d) * 2, -1, 1) * 4) / 4
        elif k == "long": y = np.maximum(sig, 0)
        else: y = np.minimum(sig, 0)
        out[k] = y
    return out


@njit(cache=True)
def weekly(y, s):
    """Размер фиксируется при входе и меняется только со сменой стороны."""
    o = np.zeros(len(y)); z = 0.
    for t in range(len(y)):
        if t == 0 or s[t] != s[t - 1] or z == 0:
            z = y[t] if y[t] == y[t] else 0.
        o[t] = z
    return o


def job(a):
    np.seterr(all="ignore"); warnings.simplefilter("ignore"); t, tf = a; b = lib.load(t, tf); x = context(b); A = {k: [] for k in NAMES}
    for f, s in CANON:
        for k, y in variants(b, x, f, s).items():
            A[k].append(pnl(b, y))
    return np.stack([np.stack(v) for v in A.values()])       # (вариант, пара, 3, месяц)


def main(tfs):
    rows, ser = [], {}
    with ProcessPoolExecutor(3) as ex:
        R = dict(zip([(t, tf) for tf in tfs for t in lib.CORE], ex.map(job, [(t, tf) for tf in tfs for t in lib.CORE])))
    for tf in tfs:
        X = {t: R[t, tf] for t in lib.CORE}; g, c = (portfolio({t: v[:, :, i] for t, v in X.items()}) for i in (0, 1)); net = g - c; sides = np.mean([X[t][:, :, 2, :120].sum(-1).mean(1) / max(ACT[t][:120].sum() / 12, 1e-9) for t in lib.CORE], 0)
        for i, k in enumerate(NAMES):
            e, e0, r = net[i].mean(0), net[0].mean(0), dict(tf=tf, key=k, group=NAMES[k][0], name=NAMES[k][1], sides=sides[i], gross_is=sharpe(g[i].mean(0)[:120])); ser[f"{tf}|{k}"] = e
            for w in ("is", "post"):
                sl = WIN[w]; q = (e0[sl].std() / e[sl].std()) if e[sl].std() > 0 else 0; z = e[sl] * q - e0[sl]                   # прирост при равном риске
                r |= {f"sr_{w}": sharpe(e[sl]), f"d_{w}": sharpe(e[sl]) - sharpe(e0[sl]), f"t_{w}": tstat(z) if i else 0., f"better_{w}": float((sharpe(net[i][:, sl]) > sharpe(net[0][:, sl])).mean())}
            rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(RES / f"filters_{'_'.join(tfs)}.csv", index=False, float_format="%.4g"); pd.DataFrame(ser).to_parquet(RES / f"filters_{'_'.join(tfs)}.parquet"); return d


if __name__ == "__main__":
    d = main(sys.argv[1].split(",")); pd.set_option("display.width", 220)
    for w in ("sr_is", "sr_post", "t_is", "t_post", "sides"):
        print(w); print(d.pivot_table(index="key", columns="tf", values=w, sort=False).round(2).T.to_string())
