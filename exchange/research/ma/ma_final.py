"""Итоговые системы: классика, лучшие по плато IS, набор без отбора, набор с мёртвой зоной и сочетание таймфреймов — против пробоя канала.

python ma_final.py systems | mirror | trades"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ma_core import ACT, CANON, RES, SG, T, TFS, WIN, ci, cost, don, hold_sign, lib, ma, pnl, portfolio, sharpe, tstat
from ma_filters import hyst

CLASSIC = [("цена / SMA 200", "SMA", 1, 200), ("цена / EMA 20", "EMA", 1, 20), ("EMA 9 / 21", "EMA", 9, 21), ("EMA 12 / 26", "EMA", 12, 26), ("SMA 10 / 30", "SMA", 10, 30), ("EMA 20 / 50", "EMA", 20, 50), ("SMA 50 / 200", "SMA", 50, 200)]
DON = (20, 40, 80, 160, 320); BAND = .5; COMBO = ("H1", "H4", "D1")


def canon(b, band):
    a = lib.atr(b, 14); y = 0
    for f, s in CANON:
        d = ma(b, f, "EMA") - ma(b, s, "EMA"); y = y + (hyst(d / (a * (s / 14) ** .5), band, False) if band else hold_sign(d))
    return y / len(CANON)


def positions(b, best):
    out = {n: hold_sign(ma(b, f, k) - ma(b, s, k)) for n, k, f, s in CLASSIC}
    F, M, S = (ma(b, n, "EMA") for n in (5, 20, 50)); out["три EMA 5 / 20 / 50"] = np.where((F > M) & (M > S), 1., np.where((F < M) & (M < S), -1., 0.))
    k, f, s = best[b.tf]; out["лучшее плато IS"] = hold_sign(ma(b, f, k) - ma(b, s, k))
    return out | {"набор EMA": canon(b, 0), "набор EMA + зона": canon(b, BAND), "набор пробоев": sum(don(b, n) for n in DON) / len(DON), "купить и держать": np.ones(b.n)}


def job(a):
    warnings.simplefilter("ignore"); np.seterr(all="ignore"); t, tf, best = a; b = lib.load(t, tf); return {k: np.stack([pnl(b, y), pnl(b, y, 1)]) for k, y in positions(b, best).items()}


def alpha(n, x, sl):
    A = np.c_[np.ones(len(x[sl])), x[sl]]; q, *_ = np.linalg.lstsq(A, n[sl], rcond=None); e = n[sl] - A @ q; v = np.linalg.inv(A.T @ A) * (e @ e) / (len(e) - 2); return q[0] / v[0, 0] ** .5


def dd(x):
    e = np.cumsum(x); return float((np.maximum.accumulate(np.maximum(e, 0)) - e).max() * 100)


def systems():
    v = pd.read_csv(RES / "validation.csv").set_index("tf"); best = {t: (v.type[t], int(v.F[t]), int(v.S[t])) for t in v.index}; J = [(t, tf, best) for tf in TFS for t in lib.INST]
    with ProcessPoolExecutor(4) as ex:
        R = {(q[0], q[1]): r for q, r in zip(J, ex.map(job, J))}
    names = list(R["BR", "H1"]); Q = {(tf, n): {t: R[t, tf][n] for t in lib.INST} for tf in TFS for n in names}
    for n in ("набор EMA", "набор EMA + зона", "набор пробоев"):
        Q["H1 + H4 + D1", n] = {t: sum(R[t, tf][n] for tf in COMBO) / 3 for t in lib.INST}
    rows, ser, inst = [], {}, []
    for (tf, n), X in Q.items():
        g, c, k = (portfolio({t: x[0, i] for t, x in X.items()}) for i in range(3)); d = portfolio({t: x[1, 0] - x[1, 1] for t, x in X.items()}); net = g - c; ser[f"{tf}|{n}"] = net; dg = {t: x[0] for t, x in Q[tf, "набор пробоев"].items()}; dn = portfolio({t: x[0] - x[1] for t, x in dg.items()}); lo, hi = ci(net)
        r = dict(tf=tf, system=n, gross_is=sharpe(g[:120]), sr_is=sharpe(net[:120]), sr_oos=sharpe(net[WIN["oos"]]), sr_ctrl=sharpe(net[WIN["ctrl"]]), sr_post=sharpe(net[120:]), sr_all=sharpe(net), lo=lo, hi=hi, stress_is=sharpe((g - 2 * c)[:120]), stress_post=sharpe((g - 2 * c)[120:]), delay_is=sharpe(d[:120]), delay_post=sharpe(d[120:]),
                 year_pct=net.mean() * 1200, maxdd=dd(net), sides=np.mean([X[t][0, 2].sum() / ACT[t].sum() * 12 for t in lib.CORE]), alpha_is=alpha(net, dn, slice(0, 120)), alpha_post=alpha(net, dn, slice(120, 144)), corr_don=np.corrcoef(net, dn)[0, 1], years_pos=int((net.reshape(12, 12).sum(1) > 0).sum()))
        for t in lib.INST:
            z = (X[t][0, 0] - X[t][0, 1]) * .03 / SG[t]; h = ACT[t]; inst.append(dict(tf=tf, system=n, inst=t, **{f"sr_{w}": sharpe(z[sl][h[sl]]) if h[sl].sum() > 5 else np.nan for w, sl in WIN.items()}))
        rows.append(r)
    pd.DataFrame(rows).to_csv(RES / "systems.csv", index=False, float_format="%.4g"); pd.DataFrame(ser).to_parquet(RES / "systems_series.parquet"); pd.DataFrame(inst).to_csv(RES / "systems_inst.csv", index=False, float_format="%.4g"); pd.set_option("display.width", 250); print(pd.DataFrame(rows).round(2).to_string())


def coarser(b, tf):
    """Старший таймфрейм из баров H1 (для зеркала: все таймфреймы должны видеть одну и ту же историю)."""
    k = b.t.floor("240min") if tf == "H4" else b.t.normalize(); d = pd.DataFrame(dict(o=b.o, h=b.h, l=b.l, c=b.c, v=b.v, raw=b.raw, roll=b.roll)).groupby(k).agg(dict(o="first", h="max", l="min", c="last", v="sum", raw="last", roll="max"))
    return lib.Bars(b.ticker, tf, pd.DatetimeIndex(d.index), *(d[q].to_numpy(float) for q in "o h l c v raw".split()), d.roll.to_numpy(bool))


def mjob(seed):
    warnings.simplefilter("ignore"); np.seterr(all="ignore"); N = {}
    for i, t in enumerate(lib.CORE):
        b = lib.load(t, "H1"); b = b if seed < 0 else lib.mirror(b, np.random.default_rng(13000 + 100 * seed + i)); B = {"H1": b, "H4": coarser(b, "H4"), "D1": coarser(b, "D1")}
        for n, f in (("набор EMA", lambda q: canon(q, 0)), ("набор EMA + зона", lambda q: canon(q, BAND)), ("набор пробоев", lambda q: sum(don(q, m) for m in DON) / 5)):
            for tf, q in B.items():
                p = pnl(q, f(q)); N.setdefault((tf, n), {})[t] = p[0] - p[1]
            N.setdefault(("H1 + H4 + D1", n), {})[t] = sum(N[tf, n][t] for tf in COMBO) / 3
    return [dict(seed=seed, tf=k[0], system=k[1], sr_is=sharpe((x := portfolio(v))[:120]), sr_post=sharpe(x[120:]), sr_all=sharpe(x)) for k, v in N.items()]


def mirror(k=200):
    with ProcessPoolExecutor(4) as ex:
        d = pd.DataFrame([r for q in ex.map(mjob, range(-1, k)) for r in q])
    d.to_csv(RES / "systems_mirror.csv.gz", index=False, float_format="%.4g"); m = d[d.seed < 0].set_index(["tf", "system"]); z = d[d.seed >= 0].set_index(["tf", "system"]); o = m[["sr_is", "sr_post", "sr_all"]].copy()
    for w in ("is", "post", "all"):
        o[f"p_{w}"] = [((z.loc[i, f"sr_{w}"] >= m.loc[i, f"sr_{w}"]).sum() + 1) / (k + 1) for i in m.index]
    o.to_csv(RES / "systems_mirror_p.csv", float_format="%.4g"); print(o.round(3))


def trades(b, y):
    """Сделки системы с позицией ±1/0: чистый результат, длительность, лучший и худший ход."""
    p = np.r_[0, y[:-1]]; p[-1] = 0; c = cost(b); lo, h, w = np.log(b.o), np.log(b.h), np.log(b.l); cut = np.flatnonzero(np.diff(p, prepend=0)); R = []
    for i, j in zip(cut, np.r_[cut[1:], b.n - 1]):
        if p[i]:
            R.append((b.t[i], b.t[j], p[i], j - i, p[i] * (lo[j] - lo[i]) - c[i] - c[j] - 2 * c[i:j][b.roll[i:j]][1 if b.roll[i] else 0:].sum(), (max(h[i:j].max() - lo[i], 0) if p[i] > 0 else max(lo[i] - w[i:j].min(), 0)), (max(lo[i] - w[i:j].min(), 0) if p[i] > 0 else max(h[i:j].max() - lo[i], 0))))
    return pd.DataFrame(R, columns="t0 t1 side bars net mfe mae".split())


def tjob(a):
    t, tf = a; b = lib.load(t, tf); at = lib.atr(b, 14); L = []
    for f, s in CANON:
        d = ma(b, f, "EMA") - ma(b, s, "EMA")
        for n, y in (("набор EMA", hold_sign(d)), ("набор EMA + зона", hyst(d / (at * (s / 14) ** .5), BAND, False))):
            L.append(trades(b, y).assign(system=n, S=s))
    return pd.concat(L).assign(inst=t, tf=tf)


def deals():
    with ProcessPoolExecutor(4) as ex:
        d = pd.concat(ex.map(tjob, [(t, tf) for tf in TFS for t in lib.CORE]))
    d["u"] = d.net / d.inst.map(SG); d["win"] = np.where(d.t1 < lib.OOS, "is", "post"); rows = []; q = []
    for (tf, n, w), z in d.groupby(["tf", "system", "win"], sort=False):
        u = np.sort(z.u.to_numpy())[::-1]; up, dn = u[u > 0], u[u <= 0]; k = max(len(u) // 20, 1); yrs = 10 if w == "is" else 2
        rows.append(dict(tf=tf, system=n, win=w, trades=len(u), exp_bp=z.net.mean() * 1e4, win_rate=100 * len(up) / len(u), payoff=up.mean() / -dn.mean(), pf=up.sum() / -dn.sum(), days=((z.t1 - z.t0).dt.total_seconds() / 86400).median(), mfe=(z.mfe / z.inst.map(SG)).median(), mae=(z.mae / z.inst.map(SG)).median(), total=u.sum(), top5=u[:k].sum(), rest=u[k:].sum()))
        q.append(pd.DataFrame(dict(tf=tf, system=n, win=w, q=np.linspace(0, 1, 201), u=np.quantile(u, np.linspace(0, 1, 201)))))
    pd.DataFrame(rows).to_csv(RES / "trades.csv", index=False, float_format="%.4g"); pd.concat(q).to_csv(RES / "trades_dist.csv", index=False, float_format="%.4g"); print(pd.DataFrame(rows).round(2).to_string())


if __name__ == "__main__":
    warnings.simplefilter("ignore"); np.seterr(all="ignore"); {"systems": systems, "mirror": mirror, "trades": deals}[sys.argv[1]]()
