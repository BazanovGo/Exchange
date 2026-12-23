"""Карты RSI: (1) каждое значение RSI × горизонт 1..250; (2) пересечение каждого уровня 1..99 вверх и вниз при каждом периоде;
(3) переходы между зонами и длительность состояний. Вход — по следующему открытию, ход — в ATR14·√h. Нуль — зеркальный рынок."""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from numba import njit
from scipy import stats as sps

import engine as E
from causal import H, bars, period
from osc import RES, WORK, lib, rsi

VP = (2, 5, 9, 14, 21, 50, 100, 200); HM = 250
XP = {"M1": (2, 3, 5, 7, 9, 14, 21, 28, 50, 100, 150, 250), "M10": tuple(range(2, 31)) + tuple(range(35, 251, 5)), "H1": tuple(range(2, 251)), "D1": tuple(range(2, 251))}


@njit(cache=True)
def value(bin_, lo, lh, ll, sc, per):
    """Суммы по (период, значение 0..100, h): число, рост, ход, квадрат хода, MFE вверх, MFE вниз."""
    A = np.zeros((3, 101, HM, 6)); n = len(lo)
    for i in range(n - HM - 1):
        p = per[i]; k = bin_[i]
        if p < 0 or k < 0 or not sc[i] > 0:
            continue
        x0 = lo[i + 1]; u = 0.0; d = 0.0
        for h in range(1, HM + 1):
            u = max(u, lh[i + h] - x0); d = max(d, x0 - ll[i + h]); q = 1 / (sc[i] * np.sqrt(h)); z = (lo[i + 1 + h] - x0) * q; z = min(8.0, max(-8.0, z))
            a = A[p, k, h - 1]; a[0] += 1; a[1] += .5 + .5 * np.sign(z); a[2] += z; a[3] += z * z; a[4] += min(u * q, 8.0); a[5] += min(d * q, 8.0)
    return A


@njit(cache=True)
def cross(idx, Z, blk, nb):
    """Суммы хода и число пересечений: [блок, уровень, вверх/вниз, горизонт] и число [блок, уровень, направление]."""
    S = np.zeros((nb, 99, 2, Z.shape[0]), np.float32); C = np.zeros((nb, 99, 2), np.float32)
    for t in range(1, len(idx)):
        i, j = idx[t - 1], idx[t]
        if i < 0 or i == j or blk[t] < 0 or not np.isfinite(Z[-1, t]):
            continue
        a, b, d = (i, j, 0) if j > i else (j, i, 1)
        for k in range(a, b):
            C[blk[t], k, d] += 1
            for h in range(Z.shape[0]):
                S[blk[t], k, d, h] += Z[h, t]
    return S, C


def vjob(a):
    t, tf, r = a; warnings.simplefilter("ignore"); b = bars(t, tf, r); per = period(b); sc = lib.atr(b) / b.c; out = []
    for n in VP:
        x = rsi(b, n); k = np.where(np.isfinite(x), np.floor(np.nan_to_num(x)), -1).astype(np.int64); out.append(value(k, np.log(b.o), np.log(b.h), np.log(b.l), sc, per))
    return np.stack(out)


def zjob(a):
    """Переходы между зонами 0–10…90–100 через 1, 5, 20 баров и средняя длительность пребывания выше/ниже уровня."""
    t, tf, r = a; b = bars(t, tf, r); T = np.zeros((3, 10, 10)); D = np.zeros((99, 2, 2)); x = rsi(b, 14); ok = np.isfinite(x); z = np.clip(np.nan_to_num(x) // 10, 0, 9).astype(int); L = E.levels(x)
    for i, h in enumerate((1, 5, 20)):
        m = ok[:-h]; np.add.at(T[i], (z[:-h][m], z[h:][m]), 1)
    for k in range(99):
        s = (L >= k + 1)[ok]; c = np.flatnonzero(np.diff(s)) + 1; g = np.diff(np.r_[0, c, len(s)]); v = s[np.r_[0, c]]
        for j in (0, 1):
            D[k, j] = [g[v == j].sum(), (v == j).sum()]
    return T, D


def xjob(a):
    t, tf, n = a; P = _C[t]; S, C = cross(E.levels(rsi(P["b"], n)), P["Z"], P["blk"], 150); return S, C


def xinit(tf, r):
    global _C
    _C = {}; warnings.simplefilter("ignore"); np.seterr(all="ignore")
    for t in lib.CORE:
        b = bars(t, tf, r); per = period(b); lo = np.log(b.o); sc = lib.atr(b) / b.c; Z = np.full((len(H), b.n), np.nan, np.float32)
        for i, h in enumerate(H):
            if not (tf == "D1" and h > 50):
                Z[i, :-h - 1] = np.clip((lo[h + 1:] - lo[1:-h]) / (sc[:-h - 1] * h ** .5), -8, 8)
        Z = Z[:7] if tf == "D1" else Z; blk = np.asarray((b.t.year - 2015) * 12 + b.t.month - 1); 
        for w in (0, 1, 2):                                    # безусловный ход каждого периода вычитается: иначе снос 2025–2026 выглядел бы подтверждением
            m = per == w
            if m.sum() > 50:
                Z[:, m] -= np.nanmean(Z[:, m], 1, keepdims=True)
        _C[t] = dict(b=b, Z=Z, blk=np.where(per >= 0, blk, -1))


def xrun(tf, r=None, nproc=4):
    rows = []; NP = XP[tf]; nh = 7 if tf == "D1" else 9
    with ProcessPoolExecutor(nproc, initializer=xinit, initargs=(tf, r)) as ex:
        for n, Q in zip(NP, zip(*[ex.map(xjob, [(t, tf, n) for n in NP], chunksize=2) for t in lib.CORE])):
            S = np.stack([q[0] for q in Q]); C = np.stack([q[1] for q in Q])[..., None]; o = np.zeros((99, 2, nh, 8), np.float32)
            for w, (a, z) in enumerate(((0, 120), (120, 132), (132, 144))):
                s, c = S[:, a:z].sum(0), C[:, a:z].sum(0); s, c = (s, c) if tf != "D1" else (s.reshape(-1, 3, 99, 2, nh).sum(1), c.reshape(-1, 3, 99, 2, 1).sum(1))
                m = s.sum(0) / np.maximum(c.sum(0), 1); e = s - m * c; k = (c > 0).sum(0); se = np.sqrt((e ** 2).sum(0) * k / np.maximum(k - 1, 1)) / np.maximum(c.sum(0), 1)
                o[..., 2 * w], o[..., 2 * w + 1] = m, np.where((k > 3) & (se > 0), m / np.maximum(se, 1e-9), np.nan)
                if w == 0:
                    mi = S[:, a:z].sum(1) / np.maximum(C[:, a:z].sum(1), 1); o[..., 6] = (np.sign(mi) == np.sign(m)).sum(0); o[..., 7] = c.sum(0)
            rows.append(o)
    np.save(WORK / f"cross_{tf}{'' if r is None else f'_m{r}'}.npy", np.stack(rows)); print("пересечения", tf, r, flush=True)


def main(tf, nproc):
    with ProcessPoolExecutor(nproc) as ex:
        for f, nm in ((vjob, "value"), (zjob, "zones")):
            for r in (None, 0):
                Q = list(ex.map(f, [(t, tf, r) for t in lib.CORE]))
                if f is vjob:
                    np.save(WORK / f"value_{tf}{'' if r is None else '_m0'}.npy", np.stack(Q).astype(np.float32))
                else:
                    np.savez(WORK / f"zones_{tf}{'' if r is None else '_m0'}.npz", T=np.stack([q[0] for q in Q]), D=np.stack([q[1] for q in Q]))
    print("значения", tf, flush=True); xrun(tf, None, nproc); xrun(tf, 0, nproc)


def collect():
    """Поправка на все пересечения таймфрейма; подтверждение по протоколу."""
    out = []; top = []
    for tf in ("M1", "M10", "H1", "D1"):
        for sfx in ("", "_m0"):
            A = np.load(WORK / f"cross_{tf}{sfx}.npy"); ok = np.isfinite(A[..., 1]) & (A[..., 7] >= 200); p = np.full(ok.shape, np.nan); p[ok] = 2 * sps.t.sf(np.abs(A[..., 1][ok]), 118 if tf != "D1" else 38); q = np.full(ok.shape, np.nan); q[ok] = lib.fdr_by(p[ok])
            sg = np.sign(A[..., 0]); po = sps.t.sf(A[..., 3] * sg, 11), sps.t.sf(A[..., 5] * sg, 11); c = (q < .05) & (A[..., 6] >= 5) & (po[0] < .05) & (po[1] < .05)
            for d in (0, 1):
                out.append(dict(tf=tf, kind="зеркало" if sfx else "рынок", side=("вверх", "вниз")[d], tests=int(ok[:, :, d].sum()), sig_is=int((q[:, :, d] < .05).sum()), confirmed=int(c[:, :, d].sum()), conf_rev=int((c & ((sg > 0) == (np.arange(2)[:, None] == 1)))[:, :, d].sum()), max_abs_t=float(np.nanmax(np.where(ok, np.abs(A[..., 1]), np.nan)[:, :, d]))))
            if not sfx:
                for i in np.argwhere(c):
                    a = A[tuple(i)]; top.append((tf, XP[tf][i[0]], i[1] + 1, ("вверх", "вниз")[i[2]], H[i[3]], a[0], a[2], a[4], a[1], a[7]))
    pd.DataFrame(out).to_csv(RES / "cross_summary.csv", index=False); t = pd.DataFrame(top, columns="tf n level side h m_is m_oos m_ctrl t_is count".split()); t.to_parquet(RES / "cross_confirmed.parquet"); print(pd.DataFrame(out).to_string()); print(t.groupby(["tf", "side", "h"]).agg(k=("n", "size"), m=("m_is", "mean"), o=("m_oos", "mean"), c=("m_ctrl", "mean")).round(3).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect()
    else:
        for tf in sys.argv[1].split(","):
            main(tf, int(os.environ.get("NPROC", 4)))
