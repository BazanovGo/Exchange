"""Тренды (направленные изменения, DC) и флеты: условные вероятности против нуля.

Порог θ — постоянная инструмента и таймфрейма: ст. откл. 20-барных лог-доходностей на IS (для TTF и COFFEE — их
собственной истории). ATR в определение тренда не входит. Для мартингала известен точный ноль:
  * гонка симметричных барьеров ±θ — 50/50;
  * возобновление тренда после отката dd раньше его слома — 1 − dd/θ;
  * средний ход до любой остановки равен нулю.
Проверка — превышение над этим нулём и над «зеркальными» траекториями с той же волатильностью."""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

import lib

TF = ("M1", "M10", "H1", "D1")
FE = ("atr_pct250", "atr_z100", "fs_5_50", "fs_14_100", "roc5", "roc20", "accel", "slope_t20", "run_len", "compress", "expand",
      "sq_dur", "corr_abs", "dir_eff", "dist_atr", "mtf", "asym_tr", "shock", "body", "volvol", "season", "season_fs",
      "atr_rv", "climax", "er20", "adx14", "hurst", "rv20")
NMIR = {"M1": 3, "M10": 20, "H1": 60, "D1": 200}


@njit(cache=True)
def episodes(x, th):
    """Тренды DC: старт (бар подтверждения), конец (бар слома), направление, максимальный ход за порогом/θ, бар экстремума."""
    out = []; s = 0; hi = x[0]; lo = x[0]; k = -1; e = x[0]; ke = 0; p = 0.0
    for i in range(len(x)):
        if s == 0:
            hi = max(hi, x[i]); lo = min(lo, x[i])
            if x[i] - lo >= th:
                s = 1
            elif hi - x[i] >= th:
                s = -1
            if s:
                k = i; e = x[i]; ke = i; p = x[i]
            continue
        if s * (x[i] - e) > 0:
            e = x[i]; ke = i
        elif s * (e - x[i]) >= th:
            out.append((k, i, s, s * (e - p) / th, ke, s * (x[i] - p) / th)); s = -s; e = x[i]; k = i; ke = i; p = x[i]
    return out


@njit(cache=True)
def pullbacks(x, d, ext, conf, th, level):
    """Первое касание отката level·θ на каждой волне тренда; исход: +1 новый экстремум раньше слома, −1 слом."""
    out = []; armed = True; i = 1; n = len(x)
    while i < n:
        if conf[i] != conf[i - 1] or ext[i] != ext[i - 1]:
            armed = True
        dd = d[i] * (ext[i] - x[i]) / th
        if armed and d[i] != 0 and dd >= level and conf[i] < i:
            armed = False; r = 0
            for j in range(i + 1, n):
                if conf[j] != conf[i]:
                    r = -1; break
                if ext[j] != ext[i]:
                    r = 1; break
            out.append((i, dd, r))
        i += 1
    return out


@njit(cache=True)
def breakouts(c, hi, lo, N, H):
    """Пробой закрытием канала Дончиана N прошлых баров после ≥ N/2 баров без пробоя. Ширина W не зависит от ATR.
    Исход: +1 — ход ещё на W/2 раньше возврата на W/2; −1 — ложный; 0 — за H баров не решилось."""
    out = []; quiet = 0; n = len(c); x = np.log(c)
    for i in range(N, n - H):
        s = 1 if c[i] > hi[i - 1] else (-1 if c[i] < lo[i - 1] else 0)
        if s and quiet >= N // 2:
            W = np.log(hi[i - 1] / lo[i - 1]); r = 0; g = 0.0; j = 0
            for j in range(1, H + 1):
                g = s * (x[i + j] - x[i])
                if g >= W / 2:
                    r = 1; break
                if g <= -W / 2:
                    r = -1; break
            ov = s * np.log(c[i] / (hi[i - 1] if s > 0 else lo[i - 1])) / W if W > 0 else 0.0
            if W > 0:
                out.append((i, s, W, r, g / W, j, ov))
        quiet = 0 if s else quiet + 1
    return out


@njit(cache=True)
def reversion(x, m, a, k, H):
    """Возврат к средней: первое удаление на k·ATR от SMA; исход — касание средней раньше хода ещё на k·ATR."""
    out = []; armed = True
    for i in range(1, len(x) - H):
        if m[i] != m[i] or a[i] != a[i]:
            continue
        z = (x[i] - m[i]) / a[i]
        if abs(z) < k / 2:
            armed = True
        if armed and abs(z) >= k:
            armed = False; s = 1 if z > 0 else -1; g = 0.0; r = 0
            for j in range(1, H + 1):
                g = -s * (x[i + j] - x[i])
                if s * (x[i + j] - m[i + j]) <= 0:
                    r = 1; break
                if g <= -k * a[i]:
                    r = -1; break
            out.append((i, s, r, g / a[i], j))
    return out


def arr(x, k):
    return np.array(x, float).reshape(-1, k) if len(x) else np.full((1, k), np.nan)


def theta(b):
    x = np.log(b.c); r = x - lib.lag(x, 20); m = b.t < lib.OOS
    return float(np.nanstd(r[m] if m.sum() > 500 else r))


NCAL = {"M1": 1, "M10": 4, "H1": 20, "D1": 100}      # зеркальных рынков для калибровки контрастов


def one(arg):
    t, tf, seed = arg; t0 = time.time(); b = lib.load(t, tf); th = theta(b)
    if seed is not None:                                # те же события на зеркальном рынке, тот же θ
        b = lib.mirror(b, np.random.default_rng(90_000 + seed))
    F = lib.features(b); x = np.log(b.c)
    per = b.period; a = np.exp(F.natr.to_numpy(float)); day = b.t.normalize(); fe = F[list(FE)]
    out = {}
    tag = {"inst": t, "tf": tf}
    # --- тренды
    d, ext, conf, px = lib.dc_state(x, th)
    E = pd.DataFrame(episodes(x, th), columns="start end dir over ext_bar total".split())
    E["bars"] = E.end - E.start; E["period"] = per[E.start]; E["day"] = day[E.start].values
    out["ep"] = pd.concat([E, fe.iloc[E.start].reset_index(drop=True)], axis=1).assign(**tag)
    # гонка ±θ/2 из состояний внутри тренда: выборка — каждый 10-й бар
    H = 500 if tf != "D1" else 120
    idx = np.arange(300, b.n - H, 10 if tf != "D1" else 5); q = np.full(b.n, th / 2)
    y, g, T = lib.race(b.c, d, q, q, H)
    R = pd.DataFrame({"i": idx, "y": y[idx], "g": g[idx] / th, "T": T[idx], "age": idx - conf[idx], "dist": (d * (x - px))[idx] / th,
                      "dd": (d * (ext - x))[idx] / th, "dir": d[idx], "period": per[idx], "day": day[idx].values})
    R = pd.concat([R, fe.iloc[idx].reset_index(drop=True)], axis=1); out["race"] = R[R.y != 9].assign(**tag)
    P = pd.DataFrame([(l,) + p for l in (.3, .5, .7) for p in pullbacks(x, d, ext, conf, th, l)], columns="level i dd y".split())
    P = P[P.y != 0].reset_index(drop=True); P["i"] = P.i.astype(int)
    imp = F.natr.to_numpy(float); eb = np.maximum.accumulate(np.where(np.r_[True, ext[1:] != ext[:-1]], np.arange(b.n), 0))
    P["pull_vol"] = imp[P.i] - imp[eb[P.i]]; P["null"] = 1 - np.minimum(P.dd, 1); P["age"] = P.i - conf[P.i]
    P["period"] = per[P.i]; P["day"] = day[P.i].values
    out["pull"] = pd.concat([P, fe.iloc[P.i].reset_index(drop=True)], axis=1).assign(**tag)
    # --- флеты и пробои
    B = []
    for N in (20, 50, 100):
        hi, lo = lib.r_extreme(b.h, N, 1.0)[0], lib.r_extreme(b.l, N, -1.0)[0]
        z = pd.DataFrame(breakouts(b.c, hi, lo, N, 5 * N), columns="i dir W y g T over".split()); z["N"] = N; B.append(z)
    B = pd.concat(B, ignore_index=True); B["i"] = B.i.astype(int); B["period"] = per[B.i]; B["day"] = day[B.i].values
    B["W_atr"] = B.W / a[B.i]; B["pre_pct"] = lib.lag(F.atr_pct250.to_numpy(float), 1)[B.i]
    out["brk"] = pd.concat([B, fe.iloc[B.i].reset_index(drop=True)], axis=1).assign(**tag)
    V = []
    for N in (20, 50):
        m = lib.smooth(x, N, 1)
        for k in (1, 1.5, 2, 2.5, 3, 4, 5, 6):
            z = pd.DataFrame(reversion(x, m, a, k, 100), columns="i dir y g T".split()); z["k"] = k; z["N"] = N; V.append(z)
    V = pd.concat(V, ignore_index=True); V["i"] = V.i.astype(int); V["period"] = per[V.i]; V["day"] = day[V.i].values
    out["rev"] = pd.concat([V, fe.iloc[V.i].reset_index(drop=True)], axis=1).assign(**tag)
    if seed is not None:
        cols = ["y", "g", "T", "age", "dist", "dd", "level", "null", "pull_vol", "N", "k", "W_atr", "over", "pre_pct"]
        for k in ("race", "pull", "brk", "rev"):
            v = out[k]; v = v[v.period == 0] if t in lib.CORE else v[:0]
            out[k] = v[["inst", "tf", "period", "day"] + [c for c in cols if c in v] + list(FE)].astype({c: "float32" for c in FE})
        return {k: out[k] for k in ("race", "pull", "brk", "rev")}
    # --- режимы ER20 и нулевые траектории
    e = lib.er(b.c, 20); mirrors = []; qs = []
    for r in range(NMIR[tf]):
        z = lib.mirror(b, np.random.default_rng(1000 + r)); xm = np.log(z.c)
        ep = arr(episodes(xm, th), 6); dm, em, cm, _ = lib.dc_state(xm, th); em_ = lib.er(z.c, 20)
        qs.append(np.nanquantile(np.abs(em_), [.2, .8]))
        pb = arr(pullbacks(xm, dm, em, cm, th, .5), 3)
        hi, lo = lib.r_extreme(z.h, 50, 1.0)[0], lib.r_extreme(z.l, 50, -1.0)[0]; bk = arr(breakouts(z.c, hi, lo, 50, 250), 7)
        rv = arr(reversion(xm, lib.smooth(xm, 20, 1), lib.atr(z) / z.c, 2.5, 100), 5)
        mirrors.append({**tag, "r": r, "n_trends": len(ep), "over_mean": ep[:, 3].mean(), "bars_median": np.median(ep[:, 1] - ep[:, 0]),
                        "p_over1": (ep[:, 3] > 1).mean(), "p_over2": (ep[:, 3] > 2).mean(), "total_mean": ep[:, 5].mean(),
                        "pull": (pb[:, 2] == 1).mean(), "brk_true": (bk[:, 3] == 1).sum() / max((bk[:, 3] != 0).sum(), 1),
                        "brk_g": bk[:, 4].mean(), "rev_p": (rv[:, 2] == 1).mean(), "rev_g": rv[:, 3].mean()})
    q = np.mean(qs, 0); out["mirror"] = pd.DataFrame(mirrors)
    st = np.where(np.isnan(e), -1, np.where(np.abs(e) > q[1], np.where(e > 0, 2, 3), np.where(np.abs(e) < q[0], 0, 1)))
    # матрица переходов через 20 баров (неперекрывающиеся окна), отдельно по терцилям перцентиля ATR
    pc = F.atr_pct250.to_numpy(float); M = []
    for nm, s_ in (("real", st), ("mirror", None)):
        if s_ is None:
            em_ = lib.er(lib.mirror(b, np.random.default_rng(1)).c, 20)
            s_ = np.where(np.isnan(em_), -1, np.where(np.abs(em_) > q[1], np.where(em_ > 0, 2, 3), np.where(np.abs(em_) < q[0], 0, 1)))
        i = np.arange(260, b.n - 20, 20)
        for ter in (-1, 0, 1, 2):
            k = np.ones(len(i), bool) if ter < 0 else np.minimum(np.nan_to_num(pc[i]) // 33.4, 2) == ter
            for p in (0, 1, 2):
                mm = k & (per[i] == p)
                c = np.zeros((4, 4), int); np.add.at(c, (s_[i][mm], s_[i + 20][mm]), 1)
                M += [{**tag, "kind": nm, "tercile": ter, "period": p, "from": u, "to": v, "n": c[u, v]} for u in range(4) for v in range(4)]
    out["trans"] = pd.DataFrame(M)
    # выживаемость флета: |ER20| ≤ медианы нуля, длительность непрерывной серии
    med = np.nanmedian(np.abs(lib.er(lib.mirror(b, np.random.default_rng(2)).c, 20))); S = []
    for nm, w in (("real", e), ("mirror", lib.er(lib.mirror(b, np.random.default_rng(3)).c, 20))):
        fl = np.abs(w) <= med; r = lib.runs_of(fl); en = np.flatnonzero((r[:-1] > 0) & (r[1:] < 0))
        S.append(pd.DataFrame({"kind": nm, "len": r[en], "period": per[en], "pct_start": pc[np.maximum((en - r[en] + 1).astype(int), 0)],
                               "next_move": np.abs(x[np.minimum(en + 21, b.n - 1)] - x[en + 1]) / a[en]}))
    out["flat"] = pd.concat(S).assign(**tag)
    for k, v in out.items():
        fl = v.select_dtypes("float64").columns; v[fl] = v[fl].astype("float32"); v.to_parquet(lib.WORK / f"ev_{k}_{t}_{tf}.parquet")
    return t, tf, round(th * 100, 3), len(E), round(time.time() - t0, 1)


def read(kind, tf=None):
    tfs = TF if tf is None else (tf,)
    return pd.concat([pd.read_parquet(lib.WORK / f"ev_{kind}_{t}_{q}.parquet") for q in tfs for t in lib.INST], ignore_index=True)


if __name__ == "__main__":
    if sys.argv[1] == "mirror":
        for tf in sys.argv[2].split(","):
            with ProcessPoolExecutor(int(sys.argv[3])) as ex:
                parts = list(ex.map(one, [(t, tf, r) for r in range(NCAL[tf]) for t in lib.CORE]))
            for k in ("race", "pull", "brk", "rev"):
                pd.concat([p[k] for p in parts], ignore_index=True).to_parquet(lib.WORK / f"mv_{k}_{tf}.parquet")
            print(tf, len(parts), flush=True)
        sys.exit()
    jobs = [(t, tf, None) for tf in sys.argv[1].split(",") for t in lib.INST]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as ex:
        r = pd.DataFrame(ex.map(one, jobs), columns="inst tf theta_pct trends sec".split())
    r.to_csv(lib.WORK / f"ev_meta_{jobs[0][1]}.csv", index=False); print(r.to_string())
