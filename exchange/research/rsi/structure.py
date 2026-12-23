"""Структура RSI: эквивалентности, размерность, синтетические контроли, фазовое пространство, скрытые состояния, насыщение,
возврат RSI против возврата цены, жизненный цикл, первое и повторное пересечение. Запуск: structure.py часть[,часть]."""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import causal
import engine as E
import feats
from osc import RES, lib, parts, rsi

TFS = ("M10", "H1", "D1")


def save(rows, name):
    d = pd.DataFrame(rows); d.to_csv(RES / f"{name}.csv", index=False, float_format="%.5g"); print(f"--- {name}\n", d.round(3).head(60).to_string(), flush=True); return d


def pool(f, jobs, n=2):
    with ProcessPoolExecutor(n) as ex:
        return list(ex.map(f, jobs))


# ------------------------------------------------------------------ эквивалентности
def equivalence():
    """Насколько чужой индикатор — функция RSI: R² по 100 квантильным корзинам RSI той же длины, и ранговая корреляция."""
    rows = []
    for tf in ("H1", "D1"):
        for n in (5, 14, 50):
            A = {}
            for t in lib.CORE:
                b = lib.load(t, tf); c = b.c; x = np.log(c); d = np.diff(c, prepend=c[0]); r, rs = rsi(b, n), rsi(b, n, "sma"); g, l = parts(b, n, "sma"); hh, ll = lib.r_extreme(b.h, n, 1.0)[0], lib.r_extreme(b.l, n, -1.0)[0]; m, s = lib.r_mean_std(c, n); a = lib.smooth(lib.true_range(b.h, b.l, c), n, 0); ema = lib.smooth(c, 2 * n - 1, 2)
                mac = lib.smooth(c, max(2, n // 2), 2) - lib.smooth(c, n, 2); ad = lib.smooth(np.abs(np.r_[0, d[1:]]), n, 0)
                with np.errstate(all="ignore"):
                    Z = {"CMO(n), простые суммы — против RSI на SMA": (100 * (g - l) / (g + l), rs), "RSI на SMA": (rs, r), "ER со знаком × доля пути (= 2·RSI_SMA − 100)": (100 * lib.er(c, n), rs), "(C − EMA(2n−1)) / средний |ΔC|": ((c - ema) / ad, r), "(C − EMA(2n−1)) / ATR": ((c - ema) / a, r), "z-оценка цены (Боллинджер)": ((c - m) / s, r), "Стохастик": ((c - ll) / (hh - ll), r), "ROC / ATR": ((c - lib.lag(c, n)) / a, r), "MACD(n/2, n) / ATR": (mac / a, r), "ADX": (lib.adx(b.h, b.l, c, n)[0], r), "ATR / C": (a / c, r)}
                for k, (y, z) in Z.items():
                    ok = np.isfinite(y) & np.isfinite(z) & (np.arange(b.n) > 10 * n); y, z = y[ok], z[ok]; q = np.searchsorted(np.quantile(z, np.arange(1, 100) / 100), z); w = np.bincount(q, minlength=100); mu = np.bincount(q, y, 100) / np.maximum(w, 1); A.setdefault(k, []).append((1 - ((y - mu[q]) ** 2).mean() / y.var(), spearmanr(y, z)[0]))
            rows += [dict(tf=tf, n=n, indicator=k, r2=np.mean([v[0] for v in V]), rho=np.mean([v[1] for v in V])) for k, V in A.items()]
    save(rows, "equivalence")


def pca():
    rows = []; load = []
    for tf in TFS:
        Q = []
        for t in lib.CORE:
            b = lib.load(t, tf); f, _ = feats.features(b); d = pd.DataFrame(f)[[k for k in f if feats.NAME[k][1] != "контроль"]].replace([np.inf, -np.inf], np.nan).dropna(); Q.append(d.iloc[::max(1, len(d) // 8000)].rank(pct=True))
        X = pd.concat(Q); C = np.corrcoef(X.to_numpy().T); w, V = np.linalg.eigh(C); w, V = w[::-1], V[:, ::-1]; p = w / w.sum(); rows.append(dict(tf=tf, features=len(w), eff_dim=float(np.exp(-(p * np.log(np.maximum(p, 1e-12))).sum())), pc1=p[0], pc3=p[:3].sum(), n90=int((p.cumsum() < .9).sum() + 1)))
        for j in range(4):
            for i in np.argsort(-np.abs(V[:, j]))[:6]:
                load.append(dict(tf=tf, pc=j + 1, share=p[j], feature=X.columns[i], loading=V[i, j]))
    save(rows, "pca"); save(load, "pca_loadings")


# ------------------------------------------------------------------ синтетика
def synth_series(kind, n, seed):
    r = np.random.default_rng(seed); s = 2e-3; e = r.standard_t(5, n) / np.sqrt(5 / 3)
    if kind == "случайное блуждание":
        x = s * e
    elif kind == "кластеры волатильности (GARCH)":
        x = np.empty(n); v = s * s
        for i in range(n):
            x[i] = np.sqrt(v) * e[i]; v = .02 * s * s + .08 * x[i] ** 2 + .9 * v
    elif kind.startswith("автокорреляция"):
        ph = float(kind.split()[1].replace(",", ".").replace("−", "-")); x = np.empty(n); p = 0.
        for i in range(n):
            p = x[i] = ph * p + s * e[i]
    elif kind == "режимы тренда":
        z = r.random(n) < 1 / 100; k = np.cumsum(z); x = s * e + .15 * s * r.choice([-1, 0, 1], k[-1] + 1)[k]
    else:                                                      # возврат к среднему (Орнштейн — Уленбек)
        y = np.empty(n); p = 0.
        for i in range(n):
            p = y[i] = .98 * p + s * e[i]
        x = np.diff(y, prepend=0)
    return 100 * np.exp(np.cumsum(x))


KIND = ("случайное блуждание", "кластеры волатильности (GARCH)", "автокорреляция 0,05", "автокорреляция −0,05", "режимы тренда", "возврат к среднему")


def sjob(a):
    kind, seed, n = a; N = 60000; c = synth_series(kind, N, seed); o = np.r_[c[0], c[:-1]]; b = lib.Bars("BR", "H1", pd.date_range("2015-01-01", periods=N, freq="h"), o, np.maximum(o, c), np.minimum(o, c), c, np.ones(N), c, np.zeros(N, bool)); lo = np.log(np.r_[c, c[-1]][:N]); q = np.arange(N) * 40 // N; out = {}
    R, _ = E.scan(E.levels(rsi(b, n)), np.r_[lo[0], lo[:-1]], q, b.roll, E.act((0, 3)))
    for k, a in (("mom", (1, -1)), ("con", (-1, 1))):
        w, _ = E.weights((0, 3), a); g = np.einsum("qeul,e->qul", R, w); s = 2 * g.mean(0) / np.maximum(g.std(0, ddof=1), 1e-12); out[k] = (float(s[69, 29]), float(s[49, 49]), float(s.max()), float((s > 0).mean()), float(s[np.abs(s) > 1e-9].mean()))
    return kind, seed, n, out


def synth():
    Q = pool(sjob, [(k, s, n) for k in KIND for s in range(12) for n in (5, 14, 50)], 2); d = pd.DataFrame([dict(kind=k, n=n, mech=m, classic=v[0], mid=v[1], best=v[2], share_pos=v[3], mean=v[4]) for k, s, n, o in Q for m, v in o.items()])
    save(d.groupby(["kind", "n", "mech"], sort=False).agg(classic=("classic", "mean"), classic_sd=("classic", "std"), mid=("mid", "mean"), best=("best", "mean"), best_max=("best", "max"), share_pos=("share_pos", "mean"), mean=("mean", "mean")).reset_index().to_dict("records"), "synthetic")


# ------------------------------------------------------------------ фазовое пространство, HMM
def frame(a):
    t, tf, r = a; warnings.simplefilter("ignore"); np.seterr(all="ignore"); b = causal.bars(t, tf, r); f, at = feats.features(b); o = causal.outcome(np.log(b.o), np.array([1, 5, 20])); z = o[0] / (at / b.c * np.sqrt([1, 5, 20])[:, None]); z = np.clip(z, -8, 8)
    return pd.DataFrame(dict(inst=t, per=causal.period(b), x=f["rsi14"], v=f["vel5"], a=f["acc"], inten=f["inten"], rv=f["rv20"], z1=z[0], z5=z[1], z20=z[2], er=o[2, 2], mo=b.t.year * 12 + b.t.month, i=np.arange(b.n), age=f["ph_age"], amp=f["ph_amp"])).dropna()


def phase():
    """RSI × скорость (10 × 10 по квантилям IS): ход через 5 баров; сколько клеток сохраняет знак вне выборки."""
    rows = []; summ = []
    for tf in TFS:
        for r in (None, 0):
            D = [d[d.per >= 0] for d in pool(frame, [(t, tf, r) for t in lib.CORE])]; P = []
            for d in D:
                q = lambda v: np.searchsorted(np.quantile(v[d.per == 0], np.arange(1, 10) / 10), v); P.append(d.assign(gx=q(d.x), gv=q(d.v), z=d.z5 - d.groupby(d.per > 0).z5.transform("mean")))
            p = pd.concat(P); p["w"] = np.where(p.per == 0, "is", "post"); k = p.groupby(["w", "gx", "gv", "mo"]).z.agg(["sum", "size"]).reset_index(); g = k.groupby(["w", "gx", "gv"]).apply(lambda y: pd.Series(dict(m=y["sum"].sum() / y["size"].sum(), n=y["size"].sum(), t=y["sum"].sum() / np.sqrt(((y["sum"] - y["size"] * y["sum"].sum() / y["size"].sum()) ** 2).sum() + 1e-9))), include_groups=False).reset_index()
            u = g.pivot(index=["gx", "gv"], columns="w", values=["m", "t"]); u = u.dropna(); summ.append(dict(tf=tf, kind="рынок" if r is None else "зеркало", cells=len(u), max_abs_t=u["t", "is"].abs().max(), sig=int((u["t", "is"].abs() > 3.5).sum()), corr=np.corrcoef(u["m", "is"], u["m", "post"])[0, 1], same_sign=(np.sign(u["m", "is"]) == np.sign(u["m", "post"])).mean()))
            if r is None:
                rows += g.assign(tf=tf).to_dict("records")
    pd.DataFrame(rows).to_csv(RES / "phase_space.csv", index=False, float_format="%.4g"); save(summ, "phase_summary")


def hmm():
    from hmmlearn.hmm import GaussianHMM
    rows = []
    for tf in ("H1", "D1"):
        for r in (None, 0):
            D = [d[d.per >= 0] for d in pool(frame, [(t, tf, r) for t in lib.CORE])]
            for K in (2, 3, 4):
                X = [np.c_[(d.x - 50) / 15, d.v / 15, (d.inten - d.inten[d.per == 0].mean())] for d in D]; tr = [x[(d.per == 0).to_numpy()][-20000:] for x, d in zip(X, D)]; m = GaussianHMM(K, "full", n_iter=25, random_state=0).fit(np.concatenate(tr), [len(x) for x in tr])
                S = []
                for x in X:                                    # фильтрованные вероятности: только прошлое
                    lp = m._compute_log_likelihood(x); lp = np.exp(lp - lp.max(1, keepdims=True)); al = np.empty_like(lp); p = m.startprob_
                    for i in range(len(x)):
                        p = p @ m.transmat_ * lp[i] if i else p * lp[0]; p = p / p.sum(); al[i] = p
                    S.append(al.argmax(1))
                p = pd.concat([d.assign(s=s, z5=d.z5 - d.groupby(d.per > 0).z5.transform("mean")) for d, s in zip(D, S)]); base = 0; od = np.argsort(m.means_[:, 0])
                for j, s in enumerate(od):
                    y = p[p.s == s]; e = {}
                    for w, z in (("is", y[y.per == 0]), ("post", y[y.per > 0])):
                        b = (z.z5 - base).groupby(z.mo).sum(); e[f"dir_{w}"] = (z.z5 - base).mean(); e[f"t_{w}"] = b.sum() / np.sqrt((b ** 2).sum()); e[f"er_{w}"] = z.er.mean()
                    rows.append(dict(tf=tf, kind="рынок" if r is None else "зеркало", K=K, state=j, rsi=50 + 15 * m.means_[s, 0], vel=15 * m.means_[s, 1], inten=m.means_[s, 2], stay=m.transmat_[s, s], share=len(y) / len(p), **e))
    save(rows, "hmm")


# ------------------------------------------------------------------ насыщение, возврат, жизненный цикл, повтор пересечений
def rjob(a):
    """После входа RSI14 в крайнюю зону: через сколько баров он возвращается к 50 и где в этот момент цена."""
    t, tf, r = a; b = causal.bars(t, tf, r); x = rsi(b, 14); at = lib.atr(b); per = causal.period(b); out = []; c = np.log(b.c); sc = at / b.c; xs = np.nan_to_num(x, nan=50)
    mid = np.flatnonzero((xs[1:] > 50) != (xs[:-1] > 50)) + 1
    for z in (60, 65, 70, 75, 80, 85, 90):
        for s, e in ((1, np.flatnonzero((xs[1:] > z) & (xs[:-1] <= z)) + 1), (-1, np.flatnonzero((xs[1:] < 100 - z) & (xs[:-1] >= 100 - z)) + 1)):
            j = np.searchsorted(mid, e, side="right"); ok = (j < len(mid)) & (per[e] >= 0) & (sc[e] > 0); e, j = e[ok], mid[j[ok]]; f = np.r_[True, np.searchsorted(mid, e[1:], side="right") != np.searchsorted(mid, e[:-1], side="right")] if len(e) else e.astype(bool)
            out.append(pd.DataFrame(dict(inst=t, zone=z, side=s, per=np.where(per[e] == 0, "is", "post"), bars=j - e, ret=s * (c[j] - c[e]) / sc[e], first=f)))
    return pd.concat(out)


def reversion():
    rows = []
    for tf in TFS:
        for r in (None, 0):
            d = pd.concat(pool(rjob, [(t, tf, r) for t in lib.CORE])); g = d.groupby(["zone", "side", "per"]); q = g.agg(n=("bars", "size"), med_bars=("bars", "median"), ret=("ret", "mean"), p_back=("ret", lambda v: (v < 0).mean()), p_more=("ret", lambda v: (v > 0).mean())).reset_index(); f = d.groupby(["zone", "side", "per", "first"]).ret.mean().unstack(); q["ret_first"], q["ret_repeat"] = f[True].to_numpy(), (f[False] if False in f else f[True] * np.nan).to_numpy(); rows.append(q.assign(tf=tf, kind="рынок" if r is None else "зеркало"))
    save(pd.concat(rows).to_dict("records"), "reversion")


def ljob(a):
    t, tf, r = a; b = causal.bars(t, tf, r); x = rsi(b, 14); per = causal.period(b); out = []
    ok = np.flatnonzero(np.isfinite(x))[0]; st, ext, conf, px = lib.dc_state(x[ok:], 10.0); e = np.flatnonzero(np.diff(conf)) + 1
    for i, j in zip(e[:-1], e[1:]):
        out.append((st[i], j - i, abs(ext[j - 1] - px[i]) + 10, per[ok + i]))
    return pd.DataFrame(out, columns=["dir", "dur", "amp", "per"]).assign(inst=t)


def lifecycle():
    rows = []; hz = []
    for tf in TFS:
        for r in (None, 0):
            d = pd.concat(pool(ljob, [(t, tf, r) for t in lib.CORE])); k = "рынок" if r is None else "зеркало"; d = d[d.per >= 0]
            for w, y in (("is", d[d.per == 0]), ("post", d[d.per > 0])):
                rows.append(dict(tf=tf, kind=k, win=w, n=len(y), dur_med=y.dur.median(), dur_mean=y.dur.mean(), amp_med=y.amp.median(), corr_prev=np.mean([spearmanr(g.dur[1:], g.dur[:-1])[0] for _, g in y.groupby("inst")]), amp_prev=np.mean([spearmanr(g.amp[1:], g.amp[:-1])[0] for _, g in y.groupby("inst")])))
            for a in range(1, 41):
                n = (d.dur >= a).sum(); hz.append(dict(tf=tf, kind=k, age=a, surv=n / len(d), hazard=(d.dur == a).sum() / max(n, 1)))
    save(rows, "lifecycle"); pd.DataFrame(hz).to_csv(RES / "hazard.csv", index=False, float_format="%.4g")


def saturation():
    """RSI, RS и ln RS в крайних зонах: сколько информации о величине движения теряет ограничение 0–100."""
    rows = []
    for tf in TFS:
        for n in (2, 14, 50):
            A = []
            for t in lib.CORE:
                b = lib.load(t, tf); g, l = parts(b, n); x = rsi(b, n); at = lib.atr(b); sm = (g + l) / at; ok = np.isfinite(x) & np.isfinite(sm); x, sm, g_, l_ = x[ok], sm[ok], g[ok], l[ok]; lrs = np.log((g_ + 1e-12) / (l_ + 1e-12))
                for lo, hi in ((0, 10), (10, 30), (30, 70), (70, 90), (90, 100.01)):
                    k = (x >= lo) & (x < hi)
                    if k.sum() > 30:
                        A.append((f"{lo}–{int(hi)}", k.mean(), np.quantile(sm[k], .9) / max(np.quantile(sm[k], .1), 1e-9), np.quantile(np.abs(lrs[k]), .5), (np.abs(np.diff(x))[k[1:]]).mean()))
            q = pd.DataFrame(A, columns=["zone", "share", "sum_p90_p10", "abs_ln_rs", "mean_abs_step"]).groupby("zone", sort=False).mean().reset_index(); rows += q.assign(tf=tf, n=n).to_dict("records")
    save(rows, "saturation")


if __name__ == "__main__":
    warnings.simplefilter("ignore"); np.seterr(all="ignore"); RES.mkdir(exist_ok=True)
    for p in sys.argv[1].split(","):
        globals()[p]()
