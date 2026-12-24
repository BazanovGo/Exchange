"""Экономика найденной закономерности: на M10 ход 20 баров продолжается охотнее при повышенном ATR. Вход по открытию
следующего бара в сторону хода, выход через h баров, сделки не перекрываются; порог признака — квантиль IS."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import lib


def one(t):
    b = lib.load(t, "M10"); F = lib.features(b); per = b.period; x, lo = np.log(b.c), np.log(b.o); s = np.nan_to_num(np.sign(x - lib.lag(x, 20))); tk = lib.TICK[t] / b.raw * 1e4; out = []
    core = per == 0 if t in lib.CORE else per >= 0; day = b.t.normalize().asi8 // 86_400_000_000_000
    for f in ("none", "atr_z100", "compress", "volvol", "rv20"):
        v = F[f].to_numpy(float) if f != "none" else np.zeros(b.n)
        for q in ((0,) if f == "none" else (.5, .8, .9, -.2)):          # −0.2 — нижние 20%
            e = np.nanquantile(v[core], abs(q)); g = (v >= e if q >= 0 else v <= e) & (s != 0) & (per >= 0)
            for h in (5, 10, 20):
                last = -1; ix = []
                for i in np.flatnonzero(g):
                    if i > last and i + h < b.n:
                        ix.append(i); last = i + h
                ix = np.array(ix); r = s[ix] * (x[ix + h] - lo[ix + 1]) * 1e4; c = 2 * (1 + tk[ix])
                out += [(t, f, q, h, w, int((per[ix] == p).sum()), r[per[ix] == p].mean(), r[per[ix] == p].std() / np.sqrt((per[ix] == p).sum()), c[per[ix] == p].mean()) for p, w in enumerate(("is", "oos", "ctrl")) if (per[ix] == p).sum() > 30]
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        d = pd.DataFrame([r for q in ex.map(one, lib.INST) for r in q], columns="inst feature q h win n gross_bp se_bp cost_base_bp".split())
    d.to_csv(lib.RES / "m10_momentum.csv", index=False, float_format="%.5g"); z = d[d.inst.isin(lib.CORE)].groupby(["feature", "q", "h", "win"])[["gross_bp", "cost_base_bp", "n"]].mean().unstack("win"); print(z.round(2).to_string())
