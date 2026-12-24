"""Проверка на прочность того, что осталось: ансамбли классов без отбора, задержка входа, кризисные месяцы, перенос,
экономика внутридневного разворота."""
import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import lib
import strat
import strat_analyze as sa

warnings.simplefilter("ignore")
CL = ("trend", "squeeze", "exits", "sizing", "volbreak", "switch", "meanrev", "exhaust", "falsebrk")
CRISIS = [str(p) for p in pd.period_range("2022-02", "2022-04", freq="M")] + [str(p) for p in pd.period_range("2020-03", "2020-04", freq="M")]


def delayed(arg):
    """Ансамбль каждого пятого варианта класса при исполнении на d баров позже обычного."""
    t, tf, d = arg; b = lib.load(t, tf); cx = strat.Ctx(b); out = {}
    for c in ("squeeze", "exits", "trend"):
        A = 0; g = strat.grid(c)[::5]
        for p in g:
            sig, xl, xs, a, sl, tp, tr, tm, w = strat.build(cx, c, p); s = np.r_[np.zeros(d, sig.dtype), sig[:-d]] if d else sig
            a = np.nan_to_num(a); A = A + strat.simulate(b.o, b.h, b.l, b.c, b.roll, cx.tb, cx.mon, len(cx.months), s, np.asarray(xl, bool), np.asarray(xs, bool), a, float(sl), float(tp), float(tr), int(tm), np.asarray(w, float), True)[0] / len(g)
        out[c] = sa.align(A[None], cx.months.astype(str))[0]
    return t, tf, d, out


def micro(t):
    """Внутридневной разворот: продажа верхнего и покупка нижнего дециля растяжения. Вход по открытию следующего бара."""
    rows = []
    for tf in ("M1", "M10"):
        b = lib.load(t, tf); F = lib.features(b); per = b.period; x = np.log(b.c); lo = np.log(b.o); s = np.sign(x - lib.lag(x, 20)); tk = lib.TICK[t] / b.raw * 1e4
        for f in ("ema_dist", "don_pos", "climax", "dist_atr"):
            v = F[f].to_numpy(float); m0 = per == 0 if (per == 0).sum() > 500 else per >= 0; e = np.nanquantile(v[m0], .9)
            for h in (1, 3, 5, 10, 20, 50):
                i = np.flatnonzero((v > e) & (per >= 0) & (s != 0)); i = i[i + h + 1 < b.n]
                g0 = -s[i] * (x[i + h] - x[i]) * 1e4; g1 = -s[i] * (x[i + h] - lo[i + 1]) * 1e4
                for p, nm in ((0, "is"), (1, "oos"), (2, "ctrl")):
                    q = per[i] == p
                    if q.sum() > 200:
                        rows.append((t, tf, f, h, nm, int(q.sum()), g0[q].mean(), g1[q].mean(), 2 * (tk[i][q].mean() * .5), 2 * (1 + tk[i][q].mean())))
    return rows


def stats_of(x):
    o = {k: float(sa.sharpe(x[w])) for k, w in sa.WIN.items()}; o["post"] = float(sa.sharpe(x[sa.O0:])); o["all"] = float(sa.sharpe(x))
    o["lo"], o["hi"], o["p"] = sa.boot_sr(x); _, _, o["p_post"] = sa.boot_sr(x[sa.O0:]); y = x[np.isfinite(x)]; e = np.cumsum(y); o["maxdd"] = float((np.maximum.accumulate(e) - e).max() * 100)
    o["ann_ret"] = float(y.mean() * 1200); z = np.sort(y)[:-6]; o["sr_wo_best6"] = float(sa.sharpe(z)); ix = ~np.isin(sa.MONTHS.astype(str), CRISIS); o["sr_wo_crisis"] = float(sa.sharpe(x[ix])); return o


def main():
    sg = {t: sa.sigma(t) for t in lib.INST}; rows, by, ser, yr = [], [], {}, []
    for tf in strat.TF:
        D = sa.load(tf)
        for c in CL:
            for si, sd in enumerate(sa.SIDES):
                for cs in sa.COST:
                    Z = {t: np.mean(sa.net(D[t][c][:, si], cs), 0) / sg[t] * .03 for t in lib.INST}
                    x = np.nanmean(np.stack([Z[t] for t in lib.CORE]), 0); tr = np.nanmean(np.stack([Z[t] for t in lib.TRANSFER]), 0)
                    rows.append({"tf": tf, "cls": c, "side": sd, "cost": cs, **stats_of(x), "transfer": float(sa.sharpe(tr[sa.O0:]))})
                    if cs == "base":
                        ser[f"{tf}|{c}|{sd}"] = x
                        by += [{"tf": tf, "cls": c, "side": sd, "inst": t, "sr_is": float(sa.sharpe(Z[t][:sa.O0])), "sr_post": float(sa.sharpe(Z[t][sa.O0:])), "ret_post": float(np.nansum(Z[t][sa.O0:]) * 100)} for t in lib.INST]
                        if sd == "LS":
                            yr += [(tf, c, int(y), float(np.nansum(x[sa.MONTHS.year == y]) * 100)) for y in range(2015, 2027)]
    pd.DataFrame(rows).to_csv(lib.RES / "ensembles.csv", index=False); pd.DataFrame(by).to_csv(lib.RES / "ensembles_by_instrument.csv", index=False)
    pd.DataFrame(ser, index=sa.MONTHS.astype(str)).to_parquet(lib.RES / "ensemble_series.parquet"); pd.DataFrame(yr, columns="tf cls year ret_pct".split()).to_csv(lib.RES / "ensembles_by_year.csv", index=False)
    dl = []
    with ProcessPoolExecutor(3) as ex:
        r = list(ex.map(delayed, [(t, tf, d) for tf in ("H4", "H1") for d in (0, 1, 2, 4) for t in lib.CORE])); m = [q for z in ex.map(micro, lib.INST) for q in z]
    for tf in ("H4", "H1"):
        for d in (0, 1, 2, 4):
            for c in ("squeeze", "exits", "trend"):
                x = np.nanmean(np.stack([sa.net(o[c][2]) / sg[t] * .03 for t, q, e, o in r if q == tf and e == d]), 0); dl.append((tf, c, d, float(sa.sharpe(x[:sa.O0])), float(sa.sharpe(x[sa.O0:]))))
    pd.DataFrame(dl, columns="tf cls delay sr_is sr_post".split()).to_csv(lib.RES / "delay.csv", index=False)
    pd.DataFrame(m, columns="inst tf feature h win n gross_close_bp gross_open_bp cost_opt_bp cost_base_bp".split()).to_csv(lib.RES / "micro_reversal.csv", index=False)


if __name__ == "__main__":
    main()
    e = pd.read_csv(lib.RES / "ensembles.csv"); print(e[(e.cost == "base") & (e.side == "LS")].round(2).to_string()); print(e[(e.cost == "stress") & (e.side == "LS")][["tf", "cls", "is", "post", "all"]].round(2).to_string())
    print(pd.read_csv(lib.RES / "delay.csv").round(2).to_string()); m = pd.read_csv(lib.RES / "micro_reversal.csv"); print(m[(m.feature == "ema_dist")].groupby(["tf", "h", "win"])[["gross_close_bp", "gross_open_bp", "cost_opt_bp", "cost_base_bp"]].mean().round(2).to_string())
