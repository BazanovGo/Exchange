"""Полный перебор период × U × L × механика. Запуск: surf.py ТФ[,ТФ] вариант [зерно зеркала] [процессов].

Для каждого периода по всем инструментам собираются R и N, складываются в портфель и по инструментам; затем алгебра всех
150 механик. В WORK пишутся полные поверхности (float16; для зеркал и вариантов — 8 механик KEEP и сводки stat_): mech × n × U × L × [Шарп IS, Шарп OOS+CTRL, валовой IS, сторон в год]."""
import json
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
from numba import njit
from scipy.ndimage import uniform_filter

import engine as E
from osc import WORK, lib, series

PER = np.arange(2, 251)
MECH = E.mechanics()
IS, OO, CT = slice(0, 40), slice(40, 44), slice(44, 48)
KEEP = {"mom": ((0, 3), (1, -1)), "con": ((0, 3), (-1, 1)), "zone": ((0, 1, 2, 3), (1, 0, 0, -1)), "azone": ((0, 1, 2, 3), (-1, 0, 0, 1)),
        "momL": ((0, 3), (1, 0)), "momS": ((0, 3), (0, -1)), "conL": ((0, 3), (0, 1)), "conS": ((0, 3), (-1, 0))}


KI = [MECH.index((m, tuple(x))) for m, x in KEEP.values()]


def FULL(spec, seed):
    return spec == "rma" and seed is None


def LITE(spec, seed):
    """Варианты осциллятора и зеркала считаются для 8 механик KEEP (маски U↑L↓ и все четыре события)."""
    return not FULL(spec, seed)


def sigma(t):
    b = lib.load(t, "D1"); r = pd.Series(np.log(b.c), b.t).diff(); m = r.index < lib.OOS
    return float((r[m] if m.sum() > 200 else r).std() * np.sqrt(21))


def prep(t, tf, seed=None):
    b = lib.load(t, tf)
    if seed is not None:
        b = lib.mirror(b, np.random.default_rng(9000 + seed))
    q = np.asarray((b.t.year - 2015) * 4 + b.t.quarter - 1).astype(np.int64); tb = lib.TICK[t] / b.raw
    k = np.bincount(q, minlength=E.NQ); tick = np.bincount(q, tb, E.NQ) / np.maximum(k, 1)
    return dict(b=b, lo=np.log(b.o), q=q, roll=b.roll, have=k > 0, tick=tick, w=.03 / sigma(t))


@njit(cache=True, fastmath=True)
def algebra(R, N, K, w, v, yr):
    """R[q,e,U,L], N[q,e,e',U,L] уже в деньгах портфеля; K — издержки в тех же единицах. → [4 величины, U, L]."""
    out = np.zeros((4, 99, 99), np.float32); g = np.zeros((48, 99), np.float32); s = np.zeros((48, 99), np.float32); c = np.zeros((48, 99), np.float32)
    for U in range(99):
        g[:] = 0; s[:] = 0; c[:] = 0
        for q in range(48):
            for e in range(4):
                if w[e] != 0:
                    for L in range(99):
                        g[q, L] += w[e] * R[q, e, U, L]
                for f in range(4):
                    if v[e, f] != 0:
                        for L in range(99):
                            s[q, L] += v[e, f] * N[q, e, f, U, L]; c[q, L] += v[e, f] * K[q, e, f, U, L]
        for L in range(99):
            for k, (a, b) in enumerate(((0, 40), (40, 48))):
                m = 0.0; z = 0.0; n = 0
                for q in range(a, b):
                    if yr[q]:
                        x = g[q, L] - c[q, L]; m += x; z += x * x; n += 1
                if n > 1:
                    m /= n; sd = np.sqrt(max(z / n - m * m, 0.0) * n / (n - 1)); out[k, U, L] = 2 * m / sd if sd > 1e-9 else 0
            h = 0.0; z = 0.0; n = 0
            for q in range(40):
                h += g[q, L]
            for q in range(48):
                n += yr[q]; z += s[q, L]
            out[2, U, L] = 100 * h; out[3, U, L] = 4 * z / n
    return out


U_, L_ = np.mgrid[:99, :99]; GEO = (U_ > L_, U_ < L_, U_ == L_)
STAT = ("max", "q99", "q50", "q01", "min", "pos", "plateau", "plateau_min")


def summary(o):
    """[геометрия U>L, U<L, U=L; Шарп IS, Шарп OOS+CTRL; STAT]. plateau — максимум среднего по соседям ±3 по U и L."""
    r = np.zeros((3, 2, 8), np.float32)
    for k in range(2):
        s = uniform_filter(o[k], 7, mode="nearest")
        for g, m in enumerate(GEO):
            x = o[k][m]; r[g, k] = [x.max(), *np.quantile(x, (.99, .5, .01)), x.min(), (x > 0).mean(), s[m].max(), s[m].min()]
    return r


def one(a):
    tf, spec, seed, n = a; P = _P; PR = {m: 0 for m in E.MASKS}; PN = dict(PR); PK = dict(PR); inst = {}
    core = [t for t in lib.CORE]; cnt = np.maximum(sum(P[t]["have"].astype(np.float32) for t in core), 1)
    for t, p in P.items():
        idx = E.levels(series(p["b"], int(n), spec)); cost = (p["tick"] + 1e-4).astype(np.float32); S = {}
        for m in E.MASKS:
            if (t not in core or LITE(spec, seed)) and m not in ((0, 3), (0, 1, 2, 3)):
                continue
            R, N = E.scan(idx, p["lo"], p["q"], p["roll"], E.act(m)); S[m] = (R, N)
            if t in core:
                f = (p["w"] / cnt * p["have"]).astype(np.float32)
                PR[m] = PR[m] + R * f[:, None, None, None]; PN[m] = PN[m] + N * (1 / cnt)[:, None, None, None, None].astype(np.float32); PK[m] = PK[m] + N * (f * cost)[:, None, None, None, None]
        if seed is None:
            for k, (m, x) in KEEP.items():
                w, v = E.weights(m, x); R, N = S[m]; g = np.einsum("qeul,e->qul", R, w); s = np.einsum("qeful,ef->qul", N, v); net = (g - s * cost[:, None, None]) * p["w"]
                inst[t, k] = np.stack([g[IS].sum(0), g[40:].sum(0), net[IS].sum(0), net[40:].sum(0)]).astype(np.float16)
    yr = np.any([P[t]["have"] for t in core], 0); out = np.zeros((len(MECH), 4, 99, 99), np.float16); st = np.zeros((len(MECH), 3, 2, 8), np.float32)
    for i, (m, x) in enumerate(MECH):
        if LITE(spec, seed) and i not in KI:
            continue
        w, v = E.weights(m, x); o = algebra(PR[m], PN[m], PK[m], w, v, yr); out[i] = o; st[i] = summary(o)
    return n, out if FULL(spec, seed) else out[KI], inst, st


def init(tf, seed, insts):
    global _P
    import numba
    numba.set_num_threads(1); _P = {t: prep(t, tf, seed) for t in insts}


def name(tf, spec, seed):
    return f"{tf}_{spec.replace(':', '-')}" + ("" if seed is None else f"_m{seed}")


def run(tf, spec, seed=None, procs=4):
    f = WORK / f"surf_{name(tf, spec, seed)}.npy"; done = f.with_suffix(".done.npy"); g = f.with_name(f.name.replace("surf_", "inst_")); t0 = time.time(); insts = lib.INST if seed is None else lib.CORE
    ok = np.load(done) if done.exists() else np.zeros(len(PER), bool)
    if ok.all():
        return
    mode = "r+" if done.exists() else "w+"
    A = np.lib.format.open_memmap(f, mode, np.float16, (len(MECH) if FULL(spec, seed) else len(KEEP), len(PER), 4, 99, 99))
    H = np.lib.format.open_memmap(f.with_name(f.name.replace("surf_", "stat_")), mode, np.float32, (len(MECH), len(PER), 3, 2, 8))
    B = np.lib.format.open_memmap(g, mode, np.float16, (len(lib.INST), len(KEEP), len(PER), 4, 99, 99)) if seed is None else None
    with get_context("fork").Pool(procs, init, (tf, seed, insts)) as ex:
        for z, (n, o, inst, st) in enumerate(ex.imap_unordered(one, [(tf, spec, seed, n) for n in PER[~ok]])):
            A[:, n - 2] = o; H[:, n - 2] = st
            for (t, k), v in inst.items():
                B[lib.INST.index(t), list(KEEP).index(k), n - 2] = v
            ok[n - 2] = True
            if z % 25 == 24:
                A.flush(); H.flush(); np.save(done, ok)
    A.flush(); H.flush(); np.save(done, ok)
    with open(WORK / "log.jsonl", "a") as h:
        h.write(json.dumps(dict(tf=tf, spec=spec, seed=seed, points=len(PER) * 99 * 99, mech=len(MECH), inst=len(insts), sec=round(time.time() - t0, 1))) + "\n")
    print(name(tf, spec, seed), "готово за", round(time.time() - t0), "с", flush=True)


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    seeds = [None] if len(sys.argv) < 4 or sys.argv[3] == "-" else [int(x) for x in sys.argv[3].split(",")]
    for tf in sys.argv[1].split(","):
        for sp in sys.argv[2].split(","):
            for s in seeds:
                run(tf, sp, s, int(sys.argv[4]) if len(sys.argv) > 4 else 4)
