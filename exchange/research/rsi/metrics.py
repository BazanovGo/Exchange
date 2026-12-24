"""Сделочные метрики ключевых систем (раздел 38 ТЗ): портфель CORE, издержки base, вес инструмента — 3% месячной волатильности.

Сделка — отрезок с одной позицией; MFE и MAE — в ATR14 на входе, по экстремумам баров; Монте-Карло — перестановка сделок (500–2 000 раз)."""
import warnings

import numpy as np
import pandas as pd

import causal  # noqa: F401
import candidates as C
import surf
from osc import RES, lib

TF = ("M5", "M15", "H1", "H4")


def trades(t, tf, s):
    b = lib.load(t, tf); y = C.position(b, s, {}); tick = lib.TICK[t] / b.raw; g, k = C.pnl(b, y, tick); w = .03 / surf.sigma(t); p = np.r_[0, y[:-1]]; ch = np.flatnonzero(np.diff(p, prepend=0) != 0); e = np.r_[ch[1:], b.n - 1]; at = lib.atr(b); n = (g - k * (tick + 1e-4)) * w; cs = np.r_[0, np.cumsum(n)]; out = []
    for a, z in zip(ch, e):
        d = p[a]
        if d and z > a and np.isfinite(at[a - 1]):
            hi, lo = b.h[a:z].max(), b.l[a:z].min(); o = b.o[a]; u, v = (hi - o, o - lo) if d > 0 else (o - lo, hi - o); out.append((b.t[a], t, d, z - a, cs[z] - cs[a], u / at[a - 1], v / at[a - 1]))
    return pd.DataFrame(out, columns=["t", "inst", "dir", "bars", "ret", "mfe", "mae"]), pd.Series(n, b.t).resample("D").sum(), np.abs(p).mean()


def main():
    rng = np.random.default_rng(0); se = pd.read_csv(RES / "candidates.csv"); rows = []
    for tf in TF:
        best = se[(se.tf == tf) & (se.group == "IS-плато")].iloc[0].system; q = eval(best, {"__builtins__": {}})
        for nm, s in (("контртренд 70/30, n = 14", ("con", 14, 70, 30)), ("следование 70/30, n = 14", ("mom", 14, 70, 30)), ("лучшее плато IS", q), ("пробой канала 50", "don50")):
            R = [trades(t, tf, s) for t in lib.CORE]; T = pd.concat(r[0] for r in R); D = pd.concat([r[1] for r in R], axis=1).mean(axis=1)
            for win, a, z in (("IS", "2015", "2024"), ("2025–2026", "2025", "2026")):
                x = T[(T.t >= a) & (T.t < f"{int(z) + 1}")]; d = D[a:z]; d = d[d != 0]; r = x.ret.to_numpy() / 6
                if len(r) < 10:
                    continue
                eq = d.cumsum(); dd = eq.cummax().clip(lower=0) - eq; yr = len(D[a:z]) / 365.25; pos, neg = r[r > 0], r[r < 0]; un = (dd > 0).to_numpy(); run = pd.Series(d.index).groupby((~un).cumsum()).agg(lambda v: (v.max() - v.min()).days).max(); srt = np.sort(r)[::-1]
                mc = [(lambda c: (np.maximum.accumulate(np.r_[0, c]) - np.r_[0, c]).max())(np.cumsum(rng.permutation(r))) for _ in range(500 if len(r) > 5000 else 2000)]; by = d.groupby(d.index.year).sum()
                rows.append(dict(tf=tf, system=nm, params=str(s), win=win, trades=len(r), total_pct=100 * r.sum(), year_pct=100 * d.sum() / yr, exp_bp=1e4 * r.mean() * 6, profit_factor=pos.sum() / -neg.sum(), win_rate=100 * (r > 0).mean(), payoff=pos.mean() / -neg.mean(), sharpe=np.sqrt(len(d) / yr) * d.mean() / d.std(), sortino=np.sqrt(len(d) / yr) * d.mean() / np.sqrt((np.minimum(d, 0) ** 2).mean()), maxdd_pct=100 * dd.max(), dd_days=run, mc_dd95_pct=100 * np.quantile(mc, .95), recovery=d.sum() / dd.max(), calmar=d.sum() / yr / dd.max(), bars_med=x.bars.median(), exposure=100 * np.mean([r_[2] for r_ in R]), mfe_med=x.mfe.median(), mae_med=x.mae.median(), top5_share=100 * srt[:max(1, len(r) // 20)].sum() / pos.sum(), without_top5_pct=100 * srt[max(1, len(r) // 20):].sum(), worst_day_pct=100 * d.min(), cvar99_pct=100 * d[d <= d.quantile(.01)].mean(), years_pos=f"{int((by > 0).sum())} из {len(by)}"))
        print(tf, flush=True)
    d = pd.DataFrame(rows); d.to_csv(RES / "metrics.csv", index=False, float_format="%.4g"); print(d.drop(columns="params").round(2).to_string())


if __name__ == "__main__":
    warnings.simplefilter("ignore"); np.seterr(all="ignore"); main()
