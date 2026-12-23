"""Выходы и исполнение при одинаковых входах: SL × TP (41 × 41), удержание 1..250, подтверждение × задержка (21 × 21), трейлинг,
выход по уровню RSI (99 уровней × 3 периода × 2 направления) против ATR, канала и процента. Ядро — ../atr/strat.simulate."""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import surf
from osc import RES, WORK, lib, rsi

import strat  # noqa: E402  (каталог atr добавлен в sys.path модулем osc)

INF = strat.INF; G = [INF] + [k / 4 for k in range(1, 41)]
ENTRY = {"mom14": "RSI14: ↑70 Long, ↓30 Short", "con14": "RSI14: ↑30 Long, ↓70 Short (возврат из зоны)", "early14": "RSI14: ↓30 Long, ↑70 Short (вход в зону)", "mid14": "RSI14: ↑50 Long, ↓50 Short",
         "mom2": "RSI2: ↑90 Long, ↓10 Short", "early2": "RSI2: ↓10 Long, ↑90 Short", "don50": "пробой канала 50 (контроль)", "rand": "случайные входы той же частоты, что mom14"}


def entry(b, k, R):
    n = 2 if k.endswith("2") else 14; x = R[n]; p = lib.lag(x, 1); s = np.zeros(b.n, np.int64); u = lambda z: (x > z) & (p <= z); d = lambda z: (x <= z) & (p > z)
    if k.startswith("mom"):
        z = 70 if n == 14 else 90; s[u(z)] = 1; s[d(100 - z)] = -1
    elif k == "con14":
        s[u(30)] = 1; s[d(70)] = -1
    elif k.startswith("early"):
        z = 70 if n == 14 else 90; s[d(100 - z)] = 1; s[u(z)] = -1
    elif k == "mid14":
        s[u(50)] = 1; s[d(50)] = -1
    elif k == "don50":
        h, lo = lib.lag(lib.r_extreme(b.h, 50, 1.0)[0], 1), lib.lag(lib.r_extreme(b.l, 50, -1.0)[0], 1); a = b.c > h; z = b.c < lo; s[a & ~np.r_[False, a[:-1]]] = 1; s[z & ~np.r_[False, z[:-1]]] = -1
    else:
        m = entry(b, "mom14", R); rng = np.random.default_rng(5); i = rng.choice(b.n - 300, (m != 0).sum(), replace=False) + 299; s[i] = rng.choice([-1, 1], len(i))
    return s


def confirm(s, c, k, d):
    """Сигнал действует, если k баров подряд цена закрытия остаётся по его сторону от закрытия сигнала; затем задержка d баров."""
    if k:
        z = np.zeros_like(s)
        for i in np.flatnonzero(s):
            if i + k < len(s) and np.all(s[i] * (c[i + 1:i + k + 1] - c[i]) > 0):
                z[i + k] = s[i]
        s = z
    return np.r_[np.zeros(d, s.dtype), s[:len(s) - d]] if d else s


def configs(k):
    out = [("sltp", (a, z)) for a in range(41) for z in range(41)] + [("hold", (h,)) for h in range(1, 251)] + [("trail", (t,)) for t in range(1, 41)]
    out += [("cd", (a, z)) for a in range(21) for z in range(21)]
    if k in ("don50", "mom14"):
        out += [("rsix", (n, x, d)) for n in (5, 14, 28) for x in range(1, 100) for d in (0, 1)] + [("pct", (p,)) for p in range(1, 41)] + [("donx", (m,)) for m in (5, 10, 20, 30, 40)]
    return out


def job(a):
    t, tf, k = a; b = lib.load(t, tf); tb = lib.TICK[t] / b.raw; mo = np.asarray((b.t.year - 2015) * 12 + b.t.month - 1).astype(np.int64); R = {n: rsi(b, n) for n in (2, 5, 14, 28)}; at = lib.atr(b); at = np.nan_to_num(at)
    s0 = entry(b, k, R); no = np.zeros(b.n, bool); one = np.ones(b.n); C = configs(k); w = .03 / surf.sigma(t); O = np.zeros((len(C), 144, 3), np.float32); ex = {}
    for i, (g, p) in enumerate(C):
        sl = tp = tr = INF; tm = 10 ** 9; s = s0; xl = xs = no; A = at
        if g == "sltp":
            sl, tp = G[p[0]], G[p[1]]
        elif g == "hold":
            tm = p[0]
        elif g == "trail":
            tr = p[0] / 4
        elif g == "cd":
            s = confirm(s0, b.c, *p)
        elif g == "pct":                                       # трейлинг в долях цены: p × медиана ATR/C на IS (как 0.25 ATR)
            tr = p[0] / 4; A = b.c * np.median((at / b.c)[:max(int((b.t < lib.OOS).sum()), 2000)])
        elif g == "donx":
            lo, hi = lib.lag(lib.r_extreme(b.l, p[0], -1.0)[0], 1), lib.lag(lib.r_extreme(b.h, p[0], 1.0)[0], 1); xl, xs = b.c < lo, b.c > hi
        else:                                                  # d=0: Long закрыт, когда RSI ≤ x (ослабление); d=1: когда RSI ≥ x (фиксация). Short — зеркально
            x = R[p[0]]; xl, xs = (x <= p[1], x >= 100 - p[1]) if p[2] == 0 else (x >= p[1], x <= 100 - p[1])
        o, _ = strat.simulate(b.o, b.h, b.l, b.c, b.roll, tb, mo, 144, s, xl, xs, A, sl, tp, tr, tm, one, False); z = o.sum(0)
        O[i, :, 0] = z[0] * w; O[i, :, 1] = (z[1] * 1e-4 + z[2]) * w; O[i, :, 2] = z[3]
    return O, np.bincount(mo, minlength=144) > 0


def main(tfs, nproc):
    rows = []
    for tf in tfs:
        t0 = time.time()
        with ProcessPoolExecutor(nproc) as ex:
            Q = list(ex.map(job, [(t, tf, k) for k in ENTRY for t in lib.CORE]))
        for j, k in enumerate(ENTRY):
            q = Q[j * 6:j * 6 + 6]; h = np.stack([x[1] for x in q]); m = sum(np.where(x[1][None, :, None], x[0], 0) for x in q) / h.sum(0)[None, :, None]; net = m[..., 0] - m[..., 1]
            sh = lambda x: np.sqrt(12) * x.mean(1) / np.maximum(x.std(1, ddof=1), 1e-9)
            for (g, p), a, z, st, gr, nt in zip(configs(k), sh(net[:, :120]), sh(net[:, 120:]), sh((m[..., 0] - 2 * m[..., 1])), m[:, :120, 0].sum(1), m[..., 2].sum(1)):
                rows.append((tf, k, g, *(list(p) + [-1] * (3 - len(p))), a, z, st, gr * 100, nt / 12))
        print(tf, round(time.time() - t0), "с", flush=True); pd.DataFrame(rows, columns="tf entry group p1 p2 p3 sr_is sr_post sr_stress gross_is trades_yr".split()).to_parquet(WORK / f"exits_{'_'.join(tfs)}.parquet")


if __name__ == "__main__":
    main(sys.argv[1].split(","), int(os.environ.get("NPROC", 4)))
