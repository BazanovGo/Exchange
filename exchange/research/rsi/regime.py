"""Торговля RSI по рыночным режимам и с фильтрами; HMM и кластеры состояний RSI; память цепи; адаптивная модель.

Режимы без RSI: тренд/флет — |ER| за 50 баров по терцилям IS; волатильность — перцентиль ATR за 250 баров; направление — знак хода
за 50 баров. Все известны на закрытии бара сигнала. Фильтр разрешает вход; выход не меняется."""
import causal  # noqa: F401  (каталог rsi раньше atr)
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import exits
import surf
from osc import RES, WORK, lib, rsi

import strat

E4 = ("mom14", "con14", "early14", "mid14", "mom2", "early2", "don50")
FILT = {"нет": None, "тренд (ER50 верх. терциль)": ("er", 1), "флет (ER50 ниж. терциль)": ("er", 0), "ATR-перцентиль > 67": ("atr", 1), "ATR-перцентиль < 33": ("atr", 0), "ADX14 > 25": ("adx", 1), "ADX14 < 20": ("adx", 0), "по тренду EMA200": ("ema", 1), "против тренда EMA200": ("ema", 0),
        "по VWAP дня": ("vwap", 1), "против VWAP дня": ("vwap", 0), "вне Боллинджера 20/2": ("bb", 1), "внутри Боллинджера": ("bb", 0), "Hurst > 0,5": ("hurst", 1), "Hurst < 0,5": ("hurst", 0), "Choppiness > 61,8": ("chop", 1), "Choppiness < 38,2": ("chop", 0), "MACD по сигналу": ("macd", 1), "MACD против": ("macd", 0),
        "объём выше среднего": ("vol", 1), "объём ниже среднего": ("vol", 0), "RSI старшего ТФ по сигналу": ("htf", 1), "RSI старшего ТФ против": ("htf", 0), "Donchian 50: край по сигналу": ("don", 1), "Donchian 50: край против": ("don", 0), "PSAR по сигналу": ("sar", 1), "PSAR против": ("sar", 0)}


def psar(h, lo, a0=.02, am=.2):
    n = len(h); d = np.ones(n, np.int8); s = lo[0]; e = h[0]; a = a0; u = 1
    for i in range(1, n):
        s += a * (e - s)
        if u > 0 and lo[i] < s:
            u = -1; s = e; e = lo[i]; a = a0
        elif u < 0 and h[i] > s:
            u = 1; s = e; e = h[i]; a = a0
        elif u * ((h[i] if u > 0 else lo[i]) - e) > 0:
            e = h[i] if u > 0 else lo[i]; a = min(a + a0, am)
        d[i] = u
    return d


def masks(b, s):
    """Для каждого сигнала s — выполняется ли условие (1) или противоположное (0)."""
    from numba import njit
    c = b.c; f = lib.features(b) if b.tf in lib.MIN else None; is_ = np.asarray(b.t < lib.OOS); er = np.abs(lib.er(c, 50)); a = lib.atr(b); pc = lib.r_pct(a / c, 250); q = np.nanquantile(er[is_], (1 / 3, 2 / 3)); adx = lib.adx(b.h, b.l, c, 14)[0]; m, sd = lib.r_mean_std(c, 20); z = (c - m) / sd
    ema = lib.smooth(c, 200, 2); vw = lib.day_vwap(np.asarray(b.t.normalize()).astype(np.int64), b.h, b.l, c, b.v); hu = f["hurst"].to_numpy(); tr = lib.true_range(b.h, b.l, c); hh, ll = lib.r_extreme(b.h, 14, 1.0)[0], lib.r_extreme(b.l, 14, -1.0)[0]; ch = 100 * np.log10(lib.r_mean_std(tr, 14)[0] * 14 / (hh - ll)) / np.log10(14)
    mc = lib.smooth(c, 12, 2) - lib.smooth(c, 26, 2); mh = mc - lib.smooth(mc, 9, 2); vr = b.v / lib.r_mean_std(b.v, 50)[0]; up, dn = lib.r_extreme(c, 50, 1.0)[0], lib.r_extreme(c, 50, -1.0)[0]; dp = (c - dn) / (up - dn); sar = njit(psar)(b.h, b.l)
    H = {"M5": "H1", "M15": "H1", "H1": "D1", "H4": "D1"}[b.tf]; import feats; ht = feats.htf_rsi(b, H)
    return {"er": (er < q[0], er > q[1]), "atr": (pc < 33, pc > 67), "adx": (adx < 20, adx > 25), "ema": (s * (c - ema) < 0, s * (c - ema) > 0), "vwap": (s * (c - vw) < 0, s * (c - vw) > 0), "bb": (np.abs(z) <= 2, np.abs(z) > 2), "hurst": (hu < .5, hu > .5), "chop": (ch < 38.2, ch > 61.8), "macd": (s * mh < 0, s * mh > 0),
            "vol": (vr < 1, vr > 1), "htf": (s * (ht - 50) < 0, s * (ht - 50) > 0), "don": (np.where(s > 0, dp < .2, dp > .8), np.where(s > 0, dp > .8, dp < .2)), "sar": (s * sar < 0, s * sar > 0)}


def job(a):
    t, tf, k = a; warnings.simplefilter("ignore"); np.seterr(all="ignore"); b = lib.load(t, tf); tb = lib.TICK[t] / b.raw; mo = np.asarray((b.t.year - 2015) * 12 + b.t.month - 1).astype(np.int64); s = exits.entry(b, k, {n: rsi(b, n) for n in (2, 14)}); M = masks(b, s); no = np.zeros(b.n, bool); O = []; at = np.nan_to_num(lib.atr(b)); rows = []
    for nm, f in FILT.items():
        x = s if f is None else np.where(M[f[0]][f[1]] if f[0] != "chop" else M["chop"][f[1]], s, 0); X = np.where((x == 0) & (s != 0), 0, x); inv = (s != 0) & (X == 0)          # отфильтрованный обратный сигнал закрывает позицию, но не открывает новую
        o, tl = strat.simulate(b.o, b.h, b.l, b.c, b.roll, tb, mo, 144, X, inv & (s < 0), inv & (s > 0), at, 1e9, 1e9, 1e9, 10 ** 9, np.ones(b.n), False); z = o.sum(0); w = .03 / surf.sigma(t); O.append(np.stack([z[0] * w, (z[1] * 1e-4 + z[2]) * w, z[3]], 1))
        for v in tl:
            rows.append((nm, int(v[0]), v[3]))
    r = pd.DataFrame(rows, columns=["f", "i", "g"]); r["per"] = (b.t[r.i] >= lib.OOS).astype(int); r["mo"] = mo[r.i]; r["g"] *= .03 / surf.sigma(t); r["t"] = t
    return np.stack(O), np.bincount(mo, minlength=144) > 0, r


def filters(tfs, nproc):
    rows = []
    for tf in tfs:
        with ProcessPoolExecutor(nproc) as ex:
            Q = list(ex.map(job, [(t, tf, k) for k in E4 for t in lib.CORE]))
        for j, k in enumerate(E4):
            q = Q[j * 6:j * 6 + 6]; h = np.stack([x[1] for x in q]); m = sum(np.where(x[1][None, :, None], x[0], 0) for x in q) / h.sum(0)[None, :, None]; net = m[..., 0] - m[..., 1]; r = pd.concat([x[2] for x in q]); base = r[r.f == "нет"].groupby("per").g.mean()
            for i, nm in enumerate(FILT):
                y = r[r.f == nm]; d = {}
                for p, w in ((0, "is"), (1, "post")):
                    g = y[y.per == p]; e = g.g - base[p]; by = e.groupby(g.mo).sum(); d[f"gain_{w}"] = e.mean() * 1e4; d[f"t_{w}"] = by.sum() / np.sqrt((by ** 2).sum()) if len(by) > 3 else np.nan; d[f"n_{w}"] = len(g); d[f"gross_{w}"] = g.g.mean() * 1e4
                sh = lambda x: np.sqrt(12) * x.mean() / max(x.std(ddof=1), 1e-9); rows.append(dict(tf=tf, entry=k, filt=nm, sr_is=sh(net[i, :120]), sr_post=sh(net[i, 120:]), **d))
        print("фильтры", tf, flush=True); pd.DataFrame(rows).to_csv(RES / "filters.csv", index=False, float_format="%.5g")


# ------------------------------------------------------------------ скрытые состояния, память
def memory(tfs):
    """Предсказывает ли история зон RSI (пятые доли) направление и сам RSI: порядок цепи 0..4 и длительность; выигрыш log loss на
    OOS+CTRL относительно порядка 0, миллибиты. Зеркало показывает память, созданную самим сглаживанием."""
    rows = []
    for tf in tfs:
        for r in (None, 0):
            for tgt in ("ход", "RSI"):
                L = {}
                for t in lib.CORE:
                    b = causal.bars(t, tf, r); per = causal.period(b); x = rsi(b, 14); z = np.clip(np.nan_to_num(x, nan=50) // 20, 0, 4).astype(int); lo = np.log(b.o); h = 5; y = np.zeros(b.n, int); y[:-h - 1] = lo[h + 1:] > lo[1:-h] if tgt == "ход" else x[h:-1] > x[:-h - 1]; ok = (per >= 0) & np.isfinite(x) & (np.arange(b.n) > 60); age = np.minimum(np.log2(1 + pd.Series(z).groupby((np.diff(z, prepend=-1) != 0).cumsum()).cumcount().to_numpy()).astype(int), 6)
                    st = {0: np.zeros(b.n, int)}
                    for o in (1, 2, 3, 4):
                        st[o] = sum(np.r_[np.zeros(k * 3, int), z[:b.n - k * 3]] * 5 ** k for k in range(o))
                    st["длит."] = z * 7 + age; tr, te = ok & (per == 0), ok & (per > 0)
                    for o, s in st.items():
                        K = s.max() + 1; n1, n0 = np.bincount(s[tr], y[tr], K), np.bincount(s[tr], minlength=K); p = (n1 + 100 * y[tr].mean()) / (n0 + 100); q = np.clip(p[s[te]], .001, .999); L.setdefault(o, []).append(-np.where(y[te] == 1, np.log2(q), np.log2(1 - q)).mean())
                for o in L:
                    rows.append(dict(tf=tf, kind="рынок" if r is None else "зеркало", target=tgt, order=str(o), gain_mbit=1000 * np.mean(np.array(L[0]) - np.array(L[o])), se=1000 * np.std(np.array(L[0]) - np.array(L[o]), ddof=1) / 6 ** .5))
    d = pd.DataFrame(rows); d.to_csv(RES / "memory.csv", index=False, float_format="%.4g"); print(d.pivot_table(index=["tf", "kind", "target"], columns="order", values="gain_mbit").round(2).to_string())


# ------------------------------------------------------------------ адаптивная модель
def adaptive(tf, nj):
    """Каждый год бустинг на всех признаках RSI (и отдельно на признаках цены) заново учится на прошлом и прогнозирует ход; позиция —
    знак прогноза, если |прогноз| больше порога, выбранного как квантиль прошлого; удержание 20 баров равными долями."""
    import lightgbm as lgb
    import feats
    import ml
    hz = ml.HZ[tf]; d = {}; S = {"RSI-модель": [k for k in feats.NAME if feats.NAME[k][1] != "контроль"], "цена": [k for k in feats.NAME if feats.NAME[k][1] == "контроль"], "вместе": list(feats.NAME)}
    ml.STEP = {**ml.STEP, tf: 1}; P = ml.panel(tf, lib.CORE); yr = P.t.dt.year.to_numpy(); out = []
    for nm, cols in S.items():
        pr = np.full(len(P), np.nan); q = np.full(len(P), np.nan); X = P[cols].astype(np.float32)
        for y in range(2018, 2027):
            a = np.flatnonzero((P.t < pd.Timestamp(y, 1, 1) - pd.Timedelta(days=30)).to_numpy())[::max(1, hz // 7)]; e = yr == y; m = lgb.LGBMRegressor(**{**ml.LGB, "objective": "regression"}, n_jobs=nj).fit(X.iloc[a], P.z.iloc[a]); pr[e] = m.predict(X[e]); q[e] = np.quantile(np.abs(m.predict(X.iloc[a])), .7)
        P["p"], P["q"] = pr, q
        for rule in ("знак", "порог 70%"):
            R = []
            for t, g in P[np.isfinite(pr)].groupby("inst"):
                b = lib.load(t, tf); pos = np.zeros(b.n); s = np.sign(g.p) * (np.abs(g.p) > (g.q if rule != "знак" else 0)); pos[g.i.to_numpy()] = s; w = np.convolve(pos, np.ones(hz) / hz)[:b.n]; lo = np.log(b.o); ret = np.r_[0, 0, w[:-2]] * np.r_[0, np.diff(lo)]; tn = np.abs(np.diff(np.r_[0, w[:-1]], prepend=0)) * (1e-4 + lib.TICK[t] / b.raw) + b.roll * 2 * np.abs(np.r_[0, w[:-1]]) * (1e-4 + lib.TICK[t] / b.raw)
                R.append(pd.DataFrame({"g": ret, "c": tn}, index=b.t).resample("ME").sum().loc["2018":] * .03 / surf.sigma(t))
            M = pd.concat(R, keys=range(len(R))).groupby(level=1).mean(); n = M.g - M.c; sh = lambda x: np.sqrt(12) * x.mean() / x.std(); out.append(dict(tf=tf, model=nm, rule=rule, gross_pre=sh(M.g[:"2024"]), gross_post=sh(M.g["2025":]), net_pre=sh(n[:"2024"]), net_post=sh(n["2025":]), ic_pre=P[(yr >= 2018) & (yr < 2025)][["p", "z"]].corr("spearman").iloc[0, 1], ic_post=P[yr >= 2025][["p", "z"]].corr("spearman").iloc[0, 1]))
    x = pd.DataFrame(out); x.to_csv(WORK / f"adaptive_{tf}.csv", index=False); print(x.round(3).to_string(), flush=True)


if __name__ == "__main__":
    np.seterr(all="ignore"); warnings.simplefilter("ignore"); nj = int(os.environ.get("NPROC", 3)); c = sys.argv[1]
    if c == "filters":
        filters(sys.argv[2].split(","), nj)
    elif c == "memory":
        memory(sys.argv[2].split(","))
    else:
        for t in sys.argv[2].split(","):
            adaptive(t, nj)
