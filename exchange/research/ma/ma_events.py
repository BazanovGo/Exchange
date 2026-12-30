"""Что делает цена после положения относительно средней: ход в сторону линии по расстоянию до неё и по возрасту сигнала.

Единица — шаг ATR(14)·√(S/14); ход за следующие S/2 баров. Зеркальный рынок даёт полосу случайности."""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ma_core import RES, hold_sign, lib, ma, month

D = (0, .25, .5, 1, 1.5, 2, 3, 99); AGE = (0, .1, .25, .5, 1, 2, 4, 99); SS = (20, 40, 80, 160)


def job(a):
    warnings.simplefilter("ignore"); np.seterr(all="ignore"); t, tf, seed = a; b = lib.load(t, tf); b = b if seed < 0 else lib.mirror(b, np.random.default_rng(11000 + seed)); at = lib.atr(b, 14); post = month(b) >= 120; out = []; lo = np.log(b.o)
    for s in SS:
        h = s // 2; e = ma(b, s, "EMA"); sg = hold_sign(b.c - e); u = at * (s / 14) ** .5; r = np.full(b.n, np.nan); r[:-h - 1] = (lo[h + 1:] - lo[1:-h]); r *= sg * b.c / u; i = np.arange(b.n); st = np.maximum.accumulate(np.where(np.r_[True, sg[1:] != sg[:-1]], i, 0))
        for w, v, bins in (("расстояние", np.abs(b.c - e) / u, D), ("возраст", (i - st) / s, AGE)):
            for p in (False, True):
                k = np.isfinite(r + v) & (post == p) & (sg != 0) & (i > 3 * s); q = np.digitize(v[k], bins) - 1; n = np.bincount(q, minlength=len(bins) - 1); m = np.bincount(q, r[k], len(bins) - 1)
                out += [(t, tf, seed, s, w, p, j, n[j], m[j]) for j in range(len(bins) - 1)]
    return out


def main():
    J = [(t, tf, x) for tf, k in (("M15", 10), ("H1", 40), ("H4", 100), ("D1", 100)) for x in range(-1, k) for t in lib.CORE]
    with ProcessPoolExecutor(3) as ex:
        d = pd.DataFrame([r for q in ex.map(job, J, chunksize=8) for r in q], columns="inst tf seed S what post bin n sum".split())
    d["mean"] = d["sum"] / d.n.clip(lower=1); d = d[d.n >= 10]; g = d.groupby(["what", "tf", "post", "bin", "seed"])["mean"].mean().reset_index(); real = g[g.seed < 0].set_index(["what", "tf", "post", "bin"])["mean"]
    z = g[g.seed >= 0].groupby(["what", "tf", "post", "bin"])["mean"].agg(["mean", "std", lambda x: x.quantile(.025), lambda x: x.quantile(.975)]); z.columns = ["null", "sd", "lo", "hi"]; r = z.join(real.rename("market")).reset_index(); r["z"] = (r.market - r.null) / r.sd; r.to_csv(RES / "events.csv", index=False, float_format="%.4g"); print(r.pivot_table(index=["what", "tf", "post"], columns="bin", values="z").round(1).to_string()); print(r.pivot_table(index=["what", "tf", "post"], columns="bin", values="market").round(3).to_string())


if __name__ == "__main__":
    main()
