"""Полный перебор формализации дивергенций. Экстремум цены закрытия: левое и правое окно; сигнал доступен через right баров.
Сетка: left, right ∈ LR (100 пар) × макс. расстояние × мин. ΔRSI × мин. Δцены (ATR) = 100 × 5 × 6 × 6 = 18 000; 4 класса; 9 горизонтов.
Эффект — средний ход по направлению сигнала от следующего открытия, ATR·√h, минус обычный ход в ту же сторону."""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from numba import njit
from scipy import stats as sps

import causal
from osc import RES, WORK, lib, rsi

LR = (1, 2, 3, 5, 8, 13, 21, 34, 55, 100); DM = (20, 50, 100, 250, 500); DR = (0., 1., 2., 5., 10., 20.); DP = (0., .25, .5, 1., 2., 4.); H = causal.H
CL = ("классическая бычья", "классическая медвежья", "скрытая бычья", "скрытая медвежья")


@njit(cache=True)
def scan(p, r, a, Z, blk, left, right, nb):
    """Накопление по порогам: пара экстремумов вносит вклад во все пороги, которым удовлетворяет."""
    S = np.zeros((nb, 4, 5, 6, 6, Z.shape[0]), np.float32); C = np.zeros((nb, 4, 5, 6, 6), np.float32); hi = -1; lo = -1; n = len(p)
    for t in range(left + right, n):
        i = t - right
        if r[i] != r[i] or a[i] != a[i]:
            continue
        E = True; M = True
        for j in range(i - left, t + 1):
            if j != i:
                E = E and p[j] < p[i]; M = M and p[j] > p[i]
                if not (E or M):
                    break
        if not (E or M):
            continue
        o = hi if E else lo; c = -1
        if o >= 0:
            if E and p[i] > p[o] and r[i] < r[o]:
                c = 1
            elif E and p[i] < p[o] and r[i] > r[o]:
                c = 3
            elif M and p[i] < p[o] and r[i] > r[o]:
                c = 0
            elif M and p[i] > p[o] and r[i] < r[o]:
                c = 2
        if c >= 0 and blk[t] >= 0 and np.isfinite(Z[0, t]):
            for x in range(5):
                if i - o <= DM[x]:
                    for y in range(6):
                        if abs(r[i] - r[o]) >= DR[y]:
                            for z in range(6):
                                if abs(p[i] - p[o]) >= DP[z] * a[i]:
                                    C[blk[t], c, x, y, z] += 1; S[blk[t], c, x, y, z] += Z[:, t]
        if E:
            hi = i
        else:
            lo = i
    return S, C


def job(a):
    t, tf, rs, n = a; warnings.simplefilter("ignore"); b = causal.bars(t, tf, rs); per = causal.period(b); at = lib.atr(b); fw = causal.outcome(np.log(b.o), H)[0]; Z = np.clip(fw / (at / b.c * np.sqrt(H)[:, None]), -8, 8); nh = 7 if tf == "D1" else 9; Z = Z[:nh]
    for m in (per == 0, per > 0):                              # безусловный ход каждого окна
        if m.sum() > 50:
            Z[:, m] -= np.nanmean(Z[:, m], 1, keepdims=True)
    Z = np.where(np.isfinite(Z[-1]), Z, np.nan).astype(np.float32); blk = np.asarray(b.t.year * 4 + b.t.quarter - 1 - 2015 * 4); blk = np.where(per >= 0, blk, -1); r = rsi(b, n)
    Q = [scan(b.c, r, at, Z, blk, x, y, 48) for x in LR for y in LR]; return np.stack([q[0] for q in Q]), np.stack([q[1] for q in Q])


def main(tf, rs, n, nproc):
    with ProcessPoolExecutor(nproc) as ex:
        Q = list(ex.map(job, [(t, tf, rs, n) for t in lib.CORE]))
    S = np.stack([q[0] for q in Q]); C = np.stack([q[1] for q in Q])[..., None]; sg = np.array([1, -1, 1, -1])[None, None, :, None, None, None, None]; S = S * sg; o = {}
    for w, (a, z) in {"is": (0, 40), "post": (40, 48)}.items():
        s, c = S[:, :, a:z].sum(0), C[:, :, a:z].sum(0); m = s.sum(1) / np.maximum(c.sum(1), 1); e = s - m[:, None] * c; k = (c > 0).sum(1); se = np.sqrt((e ** 2).sum(1) * k / np.maximum(k - 1, 1)) / np.maximum(c.sum(1), 1); o[w] = (m, np.where((c.sum(1) >= (100 if w == "is" else 20)) & (k > 3), m / np.maximum(se, 1e-9), np.nan), c.sum(1)[..., 0], k)
    mi = S[:, :, :40].sum(2) / np.maximum(C[:, :, :40].sum(2), 1); same = (np.sign(mi) == np.sign(o["is"][0])).sum(0)
    np.savez_compressed(WORK / f"div_{tf}_{n}{'' if rs is None else f'_m{rs}'}.npz", m=o["is"][0], t=o["is"][1], c=o["is"][2], m2=o["post"][0], t2=o["post"][1], c2=o["post"][2], same=same); print("дивергенции", tf, n, rs, flush=True)


def collect():
    rows = []; q = {}
    for tf in ("M10", "H1", "H4", "D1"):
        for n in (14,):
            for sfx in ("", "_m0"):
                z = np.load(WORK / f"div_{tf}_{n}{sfx}.npz"); t = z["t"]; ok = np.isfinite(t); p = np.full(t.shape, np.nan); p[ok] = 2 * sps.t.sf(np.abs(t[ok]), 30); q = np.full(t.shape, np.nan); q[ok] = lib.fdr_by(p[ok]); c = (q < .05) & (z["same"] >= 5) & (z["t2"] * np.sign(t) > 2.36)
                for k in range(4):
                    x = z["m"][:, k][ok[:, k]]; y = z["m2"][:, k][ok[:, k]]; rows.append(dict(tf=tf, kind="зеркало" if sfx else "рынок", cls=CL[k], tests=int(ok[:, k].sum()), mean_is=np.mean(x), mean_post=np.nanmean(y), share_pos_is=np.mean(x > 0), share_pos_post=np.mean(y > 0), max_t=np.nanmax(t[:, k]), min_t=np.nanmin(t[:, k]), sig=int((q[:, k] < .05).sum()), confirmed=int(c[:, k].sum()), classic_is=float(z["m"][33, k, 2, 1, 1, 4]), classic_post=float(z["m2"][33, k, 2, 1, 1, 4]), classic_n=int(z["c"][33, k, 2, 1, 1])))
    d = pd.DataFrame(rows); d.to_csv(RES / "divergence_summary.csv", index=False, float_format="%.4g"); print(d.round(3).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect()
    else:
        for tf in sys.argv[1].split(","):
            for rs in (None, 0):
                main(tf, rs, 14, int(os.environ.get("NPROC", 3)))
