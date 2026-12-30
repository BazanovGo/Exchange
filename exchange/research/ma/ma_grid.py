"""Полный перебор пар F < S для девяти видов средних и тот же перебор (каждый второй период) на зеркальных рынках.

python ma_grid.py real M5,M15 — рынок; python ma_grid.py mirror H1 100 — зеркала."""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ma_core import SG, TYPES, WORK, cost, lib, ma, month, periods, portfolio, scan, sharpe


def pairs(m):
    return np.array([(i, j) for i in range(m) for j in range(i + 1, m)])


def run(b, P):
    ij = pairs(len(P)); mon, c, lo = month(b), cost(b), np.log(b.o); out = []
    for k in TYPES:
        M = np.stack([ma(b, n, k) for n in P]); out.append(scan(M, ij, lo, mon, b.roll, c))
    return [np.stack(z) for z in zip(*out)]                  # (вид, пара, сторона, месяц)


def real(a):
    t, tf = a; G, C, K = run(lib.load(t, tf), periods(tf)); np.savez(WORK / f"g_{t}_{tf}.npz", G=G, C=C, K=K)


def plateau(s, ij, m):
    """Среднее точки и соседей по обоим периодам (3×3)."""
    Z = np.full((m + 2, m + 2), np.nan); Z[ij[:, 0] + 1, ij[:, 1] + 1] = s
    return np.nanmean(np.stack([Z[ij[:, 0] + 1 + a, ij[:, 1] + 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)]), 0)


def stats(X, P):
    """Сводка по перебору: X — {инструмент: (G, C)} уже по обеим сторонам."""
    ij = pairs(len(P)); g = portfolio({t: v[0] for t, v in X.items()}); n = g - portfolio({t: v[1] for t, v in X.items()}); r = {}
    for w, sl in (("is", slice(0, 120)), ("post", slice(120, 144))):
        sg, sn = sharpe(g[..., sl]), sharpe(n[..., sl])
        r |= {f"gross_{w}": sg.mean(1), f"net_{w}": sn.mean(1), f"max_{w}": sn.max(1), f"plat_{w}": np.array([plateau(s, ij, len(P)).max() for s in sn])}
    return np.stack([r[k] for k in KEYS])                    # (ключ, вид)


KEYS = [f"{k}_{w}" for w in ("is", "post") for k in ("gross", "net", "max", "plat")]


def mirror(a):
    tf, seed = a; P = periods(tf)[::2]; X = {}
    for i, t in enumerate(lib.CORE):
        b = lib.load(t, tf); b = b if seed < 0 else lib.mirror(b, np.random.default_rng(7000 + 100 * seed + i)); G, C, _ = run(b, P); X[t] = (G.sum(2), C.sum(2))
    return stats(X, P)


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True); np.seterr(all="ignore"); t0 = time.time(); assert SG
    with ProcessPoolExecutor(4) as ex:
        if sys.argv[1] == "real":
            list(ex.map(real, [(t, tf) for tf in sys.argv[2].split(",") for t in lib.INST]))
        else:
            tf, k = sys.argv[2], int(sys.argv[3]); np.save(WORK / f"mir_{tf}.npy", np.stack(list(ex.map(mirror, [(tf, s) for s in range(-1, k)]))))
    print(sys.argv[1:], round(time.time() - t0), "с", flush=True)
