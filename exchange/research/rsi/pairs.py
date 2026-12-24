"""Полный перебор пар периодов: позиция = sign(A_i − B_j) (следование) и обратная ей (против), всегда в рынке.

two — быстрый и медленный RSI, 2–250 × 2–250; sma, ema — RSI(i) и его средняя с периодом j; vel — RSI(i) и RSI(i) j баров назад;
asym — AG с периодом i и AL с периодом j (RSI с раздельными периодами относительно 50)."""
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
from numba import njit

import surf
from osc import WORK, lib, parts, rsi

P = np.arange(2, 251)


@njit(cache=True)
def run(A, B, lo, q, roll, same):
    """A[i], B[j] — ряды (или B[i,j] при same). → ход[j, квартал], стороны[j, квартал] для одного A."""
    J, n = B.shape; G = np.zeros((J, 48), np.float32); N = np.zeros((J, 48), np.float32)
    for j in range(J):
        s = 0; x0 = 0.0; b = B[j]; qp = q[0]
        for t in range(n - 1):
            d = A[t] - b[t]; X = lo[t + 1]; k = q[t + 1]
            if k != qp:
                G[j, qp] += s * (X - x0); x0 = X; qp = k
            if roll[t + 1] and s != 0:
                N[j, k] += 2
            w = 1 if d > 1e-9 else (-1 if d < -1e-9 else s)
            if w != s and d == d:
                G[j, k] += s * (X - x0); N[j, k] += abs(w - s); s = w; x0 = X
        G[j, qp] += s * (lo[n - 1] - x0)
    return G, N


def one(a):
    kind, i = a; out = 0; cost = 0; cnt = np.maximum(sum(p["have"].astype(np.float32) for p in _P.values()), 1); S = 0
    for t, p in _P.items():
        b = p["b"]
        if kind in ("two", "asym"):
            A = p["A"][i - 2]; B = p["B"]
        else:
            A = p["A"][i - 2]; B = np.stack([lib.lag(A, int(j)) if kind == "vel" else lib.smooth(A.astype(np.float64), int(j), 1 if kind == "sma" else 2) for j in P]).astype(np.float32)
        G, N = run(A, B, p["lo"], p["q"], b.roll, False); f = p["w"] / cnt; out = out + G * f; cost = cost + N * f * (p["tick"] + 1e-4); S = S + N / cnt
    return i, out.astype(np.float32), cost.astype(np.float32), S.sum(1).astype(np.float32)


def init(tf, seed, kind):
    global _P
    _P = {}
    for t in lib.CORE:
        p = surf.prep(t, tf, seed); b = p["b"]
        if kind == "asym":
            g = [parts(b, int(n)) for n in P]; p["A"], p["B"] = (np.stack([x[k] / b.c * 1e4 for x in g]).astype(np.float32) for k in (0, 1))
        else:
            p["A"] = np.stack([rsi(b, int(n)) for n in P]).astype(np.float32); p["B"] = p["A"]
        _P[t] = p


def main(tf, kind, seed=None, procs=4):
    t0 = time.time(); R = np.zeros((249, 3, 249, 48), np.float32); f = WORK / f"pairs_{kind}_{tf}{'' if seed is None else f'_m{seed}'}.npz"
    if f.exists():
        return
    init(tf, seed, kind)
    with get_context("fork").Pool(procs) as ex:
        for i, g, c, s in ex.imap_unordered(one, [(kind, int(n)) for n in P]):
            R[i - 2, 0], R[i - 2, 1], R[i - 2, 2, :, 0] = g, c, s
    np.savez_compressed(f, g=R[:, 0], c=R[:, 1], s=R[:, 2, :, 0])
    with open(WORK / "log.jsonl", "a") as h:
        h.write(json.dumps(dict(tf=tf, spec="pairs:" + kind, seed=seed, points=249 * 249, mech=2, inst=6, sec=round(time.time() - t0, 1))) + "\n")
    print(kind, tf, seed, round(time.time() - t0), "с", flush=True)


if __name__ == "__main__":
    for tf in sys.argv[1].split(","):
        for k in sys.argv[2].split(","):
            for s in ([None] if len(sys.argv) < 4 else [int(x) for x in sys.argv[3].split(",")]):
                main(tf, k, s, int(os.environ.get("NPROC", 4)))
