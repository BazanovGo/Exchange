"""Кандидаты: выбранные на IS точки, классика и ансамбли без отбора против пробоя канала и пересечения EMA (раздел 26 ТЗ).

Для каждой системы: месячный портфель CORE, издержки zero/base/stress, задержка исполнения, инструменты, перенос на TTF и COFFEE,
альфа к набору контролей (Donchian 20/50/100/200 и пары EMA) — есть ли в RSI что-то сверх обычного следования тренду."""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

import engine as E
import surf
from osc import RES, WORK, lib, rsi

CLASSIC = [("mom", 14, 70, 30), ("con", 14, 70, 30), ("zone", 14, 70, 30), ("azone", 14, 70, 30), ("mom", 14, 50, 50), ("con", 14, 50, 50), ("con", 14, 30, 70), ("con", 2, 90, 10), ("mom", 2, 90, 10)]
CTRL = [f"don{n}" for n in (20, 50, 100, 200)] + ["ema10/40", "ema20/100", "ema50/200"]
INST = lib.INST


@njit(cache=True)
def pos_rsi(idx, U, L, a, used):
    """Позиция, решённая на закрытии бара (автомат эталона)."""
    n = len(idx); y = np.zeros(n, np.int8); p = 0
    for t in range(1, n):
        i, j = idx[t - 1], idx[t]
        if i >= 0 and i != j:
            u = (i >= U) != (j >= U) and used[0 if j >= U else 1]; w = (i >= L) != (j >= L) and used[2 if j >= L else 3]
            if u and w and U != L:
                u = (U > L) == (j > i); w = not u
            if u:
                p = a[0 if j >= U else 1]
            elif w:
                p = a[2 if j >= L else 3]
        y[t] = p
    return y


def position(b, s, cache):
    if isinstance(s, str) and s.startswith("don"):
        n = int(s[3:]); h, w = lib.lag(lib.r_extreme(b.h, n, 1.0)[0], 1), lib.lag(lib.r_extreme(b.l, n, -1.0)[0], 1); z = np.where(b.c > h, 1., np.where(b.c < w, -1., np.nan)); return pd.Series(z).ffill().fillna(0).to_numpy()
    if isinstance(s, str):
        a, z = map(int, s[3:].split("/")); d = np.sign(lib.smooth(b.c, a, 2) - lib.smooth(b.c, z, 2)); d[:z * 2] = 0; return np.nan_to_num(d)
    k, n, U, L = s; m, a = surf.KEEP[k] if isinstance(k, str) else surf.MECH[k]; A = np.zeros(4, np.int64); u = np.zeros(4, bool)
    for e, x in zip(m, a):
        A[e], u[e] = x, True
    if n not in cache:
        cache[n] = E.levels(rsi(b, n))
    return pos_rsi(cache[n], U, L, A, u).astype(float)


def pnl(b, y, tick, delay=0):
    """→ валовой ход и стороны на бар; позиция y[t] действует с открытия t+1+delay."""
    p = np.r_[np.zeros(1 + delay), y[:len(y) - 1 - delay]]; lo = np.log(b.o); g = np.r_[p[:-1] * np.diff(lo), 0]; s = np.abs(np.diff(p, prepend=0)) + 2 * np.abs(p) * b.roll; return g, s


def job(a):
    t, tf, specs = a; b = lib.load(t, tf); tick = lib.TICK[t] / b.raw; w = .03 / surf.sigma(t); mo = np.asarray((b.t.year - 2015) * 12 + b.t.month - 1); O = np.zeros((len(specs), 4, 144)); cache = {}
    for i, s in enumerate(specs):
        y = position(b, s, cache); g, k = pnl(b, y, tick); g2, _ = pnl(b, y, tick, 1)
        O[i] = np.stack([np.bincount(mo, v * w, 144) for v in (g, k * (tick + 1e-4), g2, k / w)])
    return O, np.bincount(mo, minlength=144) > 0


def sharpe(x):
    x = x[np.isfinite(x)]; return np.sqrt(12) * x.mean() / x.std(ddof=1) if len(x) > 5 and x.std() > 1e-9 else np.nan


def ci(x, B=1000, block=4, seed=0):
    x = x[np.isfinite(x)]; n = len(x); r = np.random.default_rng(seed); st = r.random((B, n)) < 1 / block; st[:, 0] = True; g = np.maximum.accumulate(np.where(st, np.arange(n), 0), 1); s = r.integers(0, n, (B, n)); z = x[(np.take_along_axis(s, g, 1) + np.arange(n) - g) % n]; v = np.sqrt(12) * z.mean(1) / np.maximum(z.std(1, ddof=1), 1e-9); return np.quantile(v, (.025, .975))


def ens(tf):
    """Ансамбли без отбора: все системы сетки по областям."""
    out = []
    for k in ("mom", "con"):
        for nm, ns in (("короткие n ≤ 10", (3, 5, 7, 10)), ("средние 11–40", (12, 14, 20, 28, 40)), ("длинные > 40", (50, 80, 120, 200))):
            out.append((f"ансамбль {k}, {nm}, U 60–85, L = 100 − U", [(k, n, u, 100 - u) for n in ns for u in (60, 65, 70, 75, 80, 85)]))
    return out


def main(tf, nproc):
    s = pd.read_parquet(WORK / f"select_{tf}.parquet").sort_values("plateau_is", ascending=False); s = s[~s.duplicated(["n", "plateau_is"]) & (s.sides > 6)]; pick = [(int(r.mech), int(r.n), int(r.U), int(r.L)) for r in s.groupby("geometry", sort=False).head(5).itertuples()]
    EN = ens(tf); specs = pick + CLASSIC + CTRL + [q for _, e in EN for q in e]
    with ProcessPoolExecutor(nproc) as ex:
        Q = list(ex.map(job, [(t, tf, specs) for t in INST]))
    A = np.stack([q[0] for q in Q]); H = np.stack([q[1] for q in Q]); core = [i for i, t in enumerate(INST) if t in lib.CORE]; w = H[core][:, None, None] / np.maximum(H[core].sum(0), 1); M = (A[core] * w).sum(0); rows = []; ser = {}; nc = len(pick) + len(CLASSIC); ctl = np.stack([M[nc + i, 0] - M[nc + i, 1] for i in range(len(CTRL))])
    sysm = [("IS-плато", p, [i]) for i, p in enumerate(pick)] + [("классика", p, [len(pick) + i]) for i, p in enumerate(CLASSIC)] + [("контроль", c, [nc + i]) for i, c in enumerate(CTRL)] + [("контроль", "все 7 контролей", list(range(nc, nc + 7)))]; j = nc + 7
    for nm, e in EN:
        sysm.append(("ансамбль", nm, list(range(j, j + len(e))))); j += len(e)
    for grp, nm, ix in sysm:
        g, c, d, k = M[ix].mean(0); n = g - c; B = np.c_[np.ones(144), ctl.mean(0)]; act = H.any(0)
        def alpha(sl):
            x, y = B[sl], n[sl]; q, *_ = np.linalg.lstsq(x, y, rcond=None); e = y - x @ q; v = np.linalg.inv(x.T @ x) * (e @ e) / (len(y) - 2); return q[0] / np.sqrt(v[0, 0]), q[1], np.corrcoef(x[:, 1], y)[0, 1]
        ai, ap = alpha(slice(0, 120)), alpha(slice(120, 144)); lo, hi = ci(n[act]); el = {}
        for i, t in enumerate(INST):
            x = (A[i][ix, 0] - A[i][ix, 1]).mean(0); h = H[i]; el[f"{t}_is"], el[f"{t}_post"] = sharpe(x[:120][h[:120]]), sharpe(x[120:][h[120:]])
        rows.append(dict(tf=tf, group=grp, system=str(nm), gross_is=sharpe(g[:120]), sr_is=sharpe(n[:120]), sr_oos=sharpe(n[120:132]), sr_ctrl=sharpe(n[132:]), sr_post=sharpe(n[120:]), stress_is=sharpe((g - 2 * c)[:120]), stress_post=sharpe((g - 2 * c)[120:]), delay_is=sharpe((d - c)[:120]), delay_post=sharpe((d - c)[120:]), sides=k[act].sum() / act.sum() * 12, lo=lo, hi=hi, alpha_t_is=ai[0], alpha_t_post=ap[0], beta=ai[1], corr_ctl=ai[2], pos_inst_is=sum(el[f"{t}_is"] > 0 for t in lib.CORE), pos_inst_post=sum(el[f"{t}_post"] > 0 for t in INST), **el)); ser[f"{tf}|{grp}|{nm}"] = n
    d = pd.DataFrame(rows); d.to_parquet(WORK / f"cand_{tf}.parquet"); pd.DataFrame(ser).to_parquet(WORK / f"candser_{tf}.parquet"); print(d.iloc[:, :20].round(2).to_string(), flush=True)


def collect():
    T = [t for t in ("M5", "M15", "H1", "H4") if (WORK / f"cand_{t}.parquet").exists()]; pd.concat(pd.read_parquet(WORK / f"cand_{t}.parquet") for t in T).to_csv(RES / "candidates.csv", index=False, float_format="%.4g"); pd.concat([pd.read_parquet(WORK / f"candser_{t}.parquet") for t in T], axis=1).astype("float32").to_parquet(RES / "candidate_series.parquet")


if __name__ == "__main__":
    warnings.simplefilter("ignore"); np.seterr(all="ignore")
    collect() if sys.argv[1] == "collect" else [main(t, 2) for t in sys.argv[1].split(",")]
