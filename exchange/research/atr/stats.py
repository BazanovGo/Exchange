"""Прогностическая способность: ранговые IC, условные распределения по децилям состояния, достижение уровней.

IC считается внутри блока (месяц; для D1 — квартал) и усредняется по блокам: так перекрытие горизонтов и
кластеры волатильности не раздувают число наблюдений.  Цели: dir — будущая доходность; cont — она же со знаком хода за
20 баров; rv — ln будущей реализованной волатильности; er — будущий коэффициент эффективности; mfe —
ln(наибольший будущий размах от цены / текущий ATR)."""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.stats import rankdata

import lib

TF = ("M1", "M10", "H1", "D1")
KS = np.array([.5, 1, 1.5, 2, 3, 4, 5, 7, 10.])
TOUCH = ("atr_pct250", "fs_5_50", "season", "compress", "dist_atr", "run_len")
TARGETS = ("dir", "cont", "rv", "er", "mfe")


def targets(b, F, fw):
    a = np.exp(F.natr.to_numpy(float)); x = np.log(b.c); s = np.sign(x - lib.lag(x, 20))
    with np.errstate(divide="ignore", invalid="ignore"):
        rng = np.log(np.maximum(np.maximum(fw[3], fw[4]), 1e-7) / a)
        return np.stack([fw[0], fw[0] * s, np.log(np.maximum(fw[1], 1e-7)), fw[2], rng]).astype(np.float32), s


def ic_blocks(X, Y, block, per):
    """Спирмен каждого признака с каждой целью внутри блока. → (блоки, признаки, цели×горизонты), период блока."""
    out, lab, bid = [], [], []
    Z = Y.reshape(-1, Y.shape[-1]).T
    cut = np.r_[0, np.flatnonzero(np.diff(block)) + 1, len(block)]
    for a, e in zip(cut[:-1], cut[1:]):
        m = per[a:e] >= 0
        x, z = X[a:e][m], Z[a:e][m]
        ok = np.isfinite(x).all(1) & np.isfinite(z).all(1); x, z = x[ok], z[ok]
        if len(x) < 30:
            continue
        rx, rz = rankdata(x, axis=0), rankdata(z, axis=0)
        rx -= rx.mean(0); rz -= rz.mean(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = rx.T @ rz / np.sqrt((rx ** 2).sum(0)[:, None] * (rz ** 2).sum(0)[None])
        out.append(c.astype(np.float32)); lab.append(int(np.median(per[a:e][m]))); bid.append(block[a])
    return np.array(out), np.array(lab), np.array(bid)


def one(arg):
    t, tf = arg; t0 = time.time()
    b = lib.load(t, tf); F = lib.features(b); per = b.period
    hor = np.array(lib.HORIZONS); fw = lib.forward(b.h, b.l, b.c, hor); Y, sg = targets(b, F, fw)
    blk = np.asarray(b.t.year * 12 + b.t.month - 1); blk = blk // 3 if tf == "D1" else blk
    ic, lab, bid = ic_blocks(F.to_numpy(np.float32), Y, blk, per)
    np.savez_compressed(lib.WORK / f"ic_{t}_{tf}.npz", ic=ic, lab=lab, bid=bid)
    q = np.array(lib.er_null(b))                       # пороги режима: квантили |ER20| нулевого рынка
    er20 = fw[2][5]; tr_, fl_ = er20 > q[1], er20 < q[0]
    a = np.exp(F.natr.to_numpy(float)); is_ = per == 0 if (per == 0).sum() > 500 else per >= 0
    rows, rt = [], []
    base = {}
    for f in list(lib.ATR_FEATURES) + ["rv20", "er20", "adx14", "hurst", "don_pos"]:
        v = F[f].to_numpy(float); ed = np.nanquantile(v[is_], np.arange(.1, 1, .1)); g = np.searchsorted(ed, v, side="right")
        g[~np.isfinite(v)] = -1
        for p in (0, 1, 2):
            mp = per == p
            for d in range(-1, 10):
                m = mp & (g == d) if d >= 0 else mp & (g >= 0)      # d = −1 — безусловное распределение периода
                if m.sum() < 30 or (d == -1 and f != "natr"):
                    continue
                for k, h in enumerate(hor):
                    r = fw[0, k][m]; o = np.isfinite(r); r = r[o].astype(float); s = sg[m][o]; am = a[m][o]
                    if len(r) < 30:
                        continue
                    u, dn = fw[3, k][m][o], fw[4, k][m][o]; mf, ma = np.where(s > 0, u, dn), np.where(s > 0, dn, u)
                    z = r / am / np.sqrt(h)
                    w = np.clip(z, -8, 8)
                    rows.append((t, tf, f, p, d, h, len(r), r.mean() * 1e4, (r > 0).mean(), z.mean(), (z * s).mean(),
                                 (r * s > 0).mean(), fw[1, k][m][o].mean() * 1e4, fw[2, k][m][o].mean(), (mf / am).mean(),
                                 (ma / am).mean(), r.std() * 1e4, sps.skew(w), sps.kurtosis(w),
                                 tr_[m][o].mean(), fl_[m][o].mean()))
    up, dn = lib.first_touch(b.h, b.l, b.c, a * b.c, KS, 100)
    for f in TOUCH:
        v = F[f].to_numpy(float); ed = np.nanquantile(v[is_], np.arange(.1, 1, .1)); g = np.searchsorted(ed, v, side="right")
        for p in (0, 1, 2):
            for d in range(10):
                m = (per == p) & (g == d) & np.isfinite(v) & (up[0] >= 0) & (sg != 0) & np.isfinite(sg)
                if m.sum() < 30:
                    continue
                for j, k in enumerate(KS):
                    T = np.where(sg[m] > 0, up[j][m], dn[j][m]); A = np.where(sg[m] > 0, dn[j][m], up[j][m])
                    first = (T > 0) & ((A == 0) | (T < A)); lose = (A > 0) & ((T == 0) | (A < T))
                    rt.append((t, tf, f, p, d, k, m.sum(), (T > 0).mean(), (A > 0).mean(), first.mean(), lose.mean(),
                               np.median(T[T > 0]) if (T > 0).any() else np.nan))
    pd.DataFrame(rows, columns="inst tf feature period decile h n mean_bp p_up z zcont p_cont rv_bp er mfe mae sd_bp skew kurt p_trend p_flat".split()).to_parquet(lib.WORK / f"states_{t}_{tf}.parquet")
    pd.DataFrame(rt, columns="inst tf feature period decile k n p_with p_against p_with_first p_against_first med_bars".split()).to_parquet(lib.WORK / f"touch_{t}_{tf}.parquet")
    return t, tf, b.n, q.tolist(), round(time.time() - t0, 1)


NCAL = {"M1": 1, "M10": 3, "H1": 12, "D1": 60}


def null_one(arg):
    """Те же IC на зеркальном рынке (только IS): среднее по блокам каждого инструмента."""
    t, tf, r = arg; b = lib.mirror(lib.load(t, tf), np.random.default_rng(70_000 + r)); F = lib.features(b); per = b.period
    fw = lib.forward(b.h, b.l, b.c, np.array(lib.HORIZONS)); Y, _ = targets(b, F, fw)
    blk = np.asarray(b.t.year * 12 + b.t.month - 1); blk = blk // 3 if tf == "D1" else blk
    ic, lab, bid = ic_blocks(F.to_numpy(np.float32), Y, blk, np.where(per == 0, 0, -1)); return ic, bid


def nulls(tf):
    jobs = [(t, tf, r) for r in range(NCAL[tf]) for t in lib.CORE]
    with ProcessPoolExecutor(int(__import__("os").environ.get("NPROC", 4))) as ex:
        out = list(ex.map(null_one, jobs))
    m = []                                                     # по реплике: среднее по инструментам, затем по блокам
    for r in range(NCAL[tf]):
        q = out[r * 6:(r + 1) * 6]; ids = sorted({i for _, b in q for i in b}); cube = np.full((len(ids), 6) + q[0][0].shape[1:], np.nan, np.float32)
        for j, (ic, b) in enumerate(q):
            for c, i in zip(ic, b):
                cube[ids.index(i), j] = c
        m.append(np.nanmean(cube, 1))
    x = np.concatenate(m); np.savez(lib.WORK / f"icnull_{tf}.npz", mean=np.nanmean(x, 0), se=np.nanstd(x, 0) / np.sqrt(np.isfinite(x).sum(0))); print(tf, x.shape, flush=True)


def collect():
    names = list(lib.ATR_FEATURES) + list(lib.BASE_FEATURES); H = lib.HORIZONS
    rows = []; inst_rows = []
    for tf in TF:
        S = {t: np.load(lib.WORK / f"ic_{t}_{tf}.npz") for t in lib.INST}
        for p in (0, 1, 2):
            pool = lib.CORE if p == 0 else lib.INST
            ids = sorted({i for t in pool for i, l in zip(S[t]["bid"], S[t]["lab"]) if l == p})
            cube = np.full((len(ids), len(pool), len(names), len(TARGETS) * len(H)), np.nan)
            for j, t in enumerate(pool):
                z = S[t]
                if not len(z["ic"]):
                    continue
                for c, i, l in zip(z["ic"], z["bid"], z["lab"]):
                    if l == p:
                        cube[ids.index(i), j] = c
            with np.errstate(all="ignore"):
                import warnings
                warnings.simplefilter("ignore")
                series = np.nanmean(cube, 1).reshape(len(ids), -1); m, se, tt = lib.nw_t(series, 2)
                by = np.nanmean(cube, 0)                                          # инструмент × признак × цель
            T = np.isfinite(series).sum(0)
            z0 = np.load(lib.WORK / f"icnull_{tf}.npz"); dirl = np.tile(np.repeat([y in ("dir", "cont", "er") for y in TARGETS], len(H)), len(names))
            nm, ns = np.where(dirl, z0["mean"].ravel(), 0), np.where(dirl, z0["se"].ravel(), 0)      # rv и mfe зеркало сохраняет по построению
            m = m - nm; by = by - nm.reshape(by.shape[1:]); se = np.hypot(se, ns); tt = m / se; pv = 2 * sps.t.sf(np.abs(tt), np.maximum(T - 1, 1))
            for q, (f, y) in enumerate((f, y) for f in range(len(names)) for y in range(len(TARGETS) * len(H))):
                s = by[:, f, y]; s = s[np.isfinite(s)]
                rows.append((tf, names[f], TARGETS[y // len(H)], H[y % len(H)], p, m[q], se[q], tt[q], pv[q], T[q], nm[q],
                             len(s), int((np.sign(s) == np.sign(m[q])).sum())))
                for j, t in enumerate(pool):
                    inst_rows.append((t, tf, names[f], TARGETS[y // len(H)], H[y % len(H)], p, by[j, f, y]))
    d = pd.DataFrame(rows, columns="tf feature target h period ic se t p blocks ic_null n_inst same_sign".split())
    w = d.pivot(index=["tf", "feature", "target", "h"], columns="period", values=["ic", "se", "t", "p", "blocks", "ic_null", "n_inst", "same_sign"])
    w.columns = [f"{a}_{['is', 'oos', 'ctrl'][b]}" for a, b in w.columns]; w = w.reset_index()
    # ER на горизонтах < 10 баров вырожден: при h = 1 он равен 1, если цена вообще сдвинулась. D1 × 100 дней не проверяется:
    # окно длиннее очищенной границы периода.
    w = w[~((w.target == "er") & (w.h < 10)) & ~((w.tf == "D1") & (w.h == 100))].reset_index(drop=True)
    w["group"] = np.where(w.feature.isin(lib.ATR_FEATURES), "ATR", "база")
    w["q_is"] = lib.fdr_by(w.p_is.to_numpy())
    for s in ("oos", "ctrl"):
        w[f"p1_{s}"] = sps.t.sf(w[f"t_{s}"] * np.sign(w.ic_is), np.maximum(w[f"blocks_{s}"] - 1, 1))
    # на D1 в одном году 3–4 квартальных блока: критерий применяется к среднему OOS и CTRL (Стауффер)
    z = (sps.norm.isf(w.p1_oos.clip(1e-15, 1 - 1e-15)) + sps.norm.isf(w.p1_ctrl.clip(1e-15, 1 - 1e-15))) / np.sqrt(2); w["p1_post"] = sps.norm.sf(z)
    post = np.where(w.tf == "D1", w.p1_post < .025, (w.p1_oos < .05) & (w.p1_ctrl < .05))
    w["confirmed"] = (w.q_is < .05) & post & (w.same_sign_is >= 5)
    w.to_parquet(lib.RES / "ic.parquet")
    pd.DataFrame(inst_rows, columns="inst tf feature target h period ic".split()).to_parquet(lib.RES / "ic_by_instrument.parquet")
    for k in ("states", "touch"):
        z = pd.concat(pd.read_parquet(lib.WORK / f"{k}_{t}_{tf}.parquet") for tf in TF for t in lib.INST)
        fl = z.select_dtypes("float64").columns; z[fl] = z[fl].astype("float32"); z.to_parquet(lib.RES / f"{k}.parquet")
    g = w.groupby(["group", "tf", "target"]); print(g.agg(n=("confirmed", "size"), is_=("q_is", lambda s: (s < .05).sum()), ok=("confirmed", "sum")).unstack("target").to_string())
    return w


if __name__ == "__main__":
    if "nulls" in sys.argv:
        for q in sys.argv[2].split(","):
            nulls(q)
    elif "collect" not in sys.argv:
        jobs = [(t, tf) for tf in (sys.argv[1].split(",") if len(sys.argv) > 1 else TF) for t in lib.INST]
        with ProcessPoolExecutor(int(__import__("os").environ.get("NPROC", 4))) as ex:
            r = list(ex.map(one, jobs))
        print(r)
    else:
        collect()
