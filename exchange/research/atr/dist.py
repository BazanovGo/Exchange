"""Распределения будущих ходов и MFE/MAE по состояниям ATR (перцентиль ATR14 за 250 баров: < 20, 20–80, > 80)."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import lib

ED = np.linspace(-6, 6, 61); EM = np.linspace(0, 8, 33); HS = (1, 10, 50); QS = (.01, .05, .25, .5, .75, .95, .99)


def one(arg):
    t, tf = arg; b = lib.load(t, tf); F = lib.features(b); per = b.period; hor = np.array(HS); fw = lib.forward(b.h, b.l, b.c, hor)
    a = np.exp(F.natr.to_numpy(float)); p = F.atr_pct250.to_numpy(float); x = np.log(b.c); s = np.sign(x - lib.lag(x, 20)); g = np.where(np.isfinite(p), np.where(p < 20, 0, np.where(p > 80, 2, 1)), -1)
    H, Q, J = [], [], []
    for w, m0 in (("is", per == 0), ("post", per > 0)):
        for k in range(3):
            for j, h in enumerate(HS):
                m = m0 & (g == k) & np.isfinite(fw[0, j])
                if m.sum() < 50:
                    continue
                z = fw[0, j][m] / a[m] / np.sqrt(h); c, _ = np.histogram(np.clip(z, -5.999, 5.999), ED); H += [(t, tf, w, k, h, i, int(v)) for i, v in enumerate(c)]
                Q.append((t, tf, w, k, h, int(m.sum()), z.mean(), z.std(), *np.quantile(z, QS), (np.abs(z) > 3).mean()))
            m = m0 & (g == k) & np.isfinite(fw[0, 1]) & (s != 0) & np.isfinite(s); u, d = fw[3, 1][m] / a[m], fw[4, 1][m] / a[m]
            mf, ma = np.where(s[m] > 0, u, d), np.where(s[m] > 0, d, u); c = np.histogram2d(np.clip(mf, 0, 7.99), np.clip(ma, 0, 7.99), (EM, EM))[0]
            J += [(t, tf, w, k, i, n, int(c[i, n])) for i in range(32) for n in range(32) if c[i, n]]
    return H, Q, J


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        r = list(ex.map(one, [(t, tf) for tf in ("D1", "H1", "M10") for t in lib.INST]))
    pd.DataFrame([z for x in r for z in x[0]], columns="inst tf win state h bin n".split()).to_parquet(lib.RES / "return_hist.parquet")
    pd.DataFrame([z for x in r for z in x[1]], columns=["inst", "tf", "win", "state", "h", "n", "mean", "sd"] + [f"q{int(q * 100):02d}" for q in QS] + ["p_abs3"]).to_csv(lib.RES / "return_quantiles.csv", index=False, float_format="%.5g")
    J = pd.DataFrame([z for x in r for z in x[2]], columns="inst tf win state mfe mae n".split()); J[J.inst.isin(lib.CORE)].groupby(["tf", "win", "state", "mfe", "mae"]).n.sum().reset_index().to_parquet(lib.RES / "mfe_mae_hist.parquet")
