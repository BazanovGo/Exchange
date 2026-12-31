"""Данные для графиков сделок. Показательная пара — EMA 20/80 на H4 с мёртвой зоной, одна из 26; рынки — лучший и худший
по её итогу за 2025–2026, то есть выбраны по правилу. Вся система — средний сигнал 26 пар на H1, H4 и D1 по дням."""
import warnings

import numpy as np
import pandas as pd

from ma_final import BAND, COMBO, canon, trades
from ma_core import RES, SG, cost, lib, ma, portfolio  # noqa: F401
from ma_filters import hyst


def main():
    L = []; Q = {}
    for t in lib.CORE:
        b = lib.load(t, "H4"); u = lib.atr(b, 14) * (80 / 14) ** .5; f, s = ma(b, 20, "EMA"), ma(b, 80, "EMA"); y = hyst((f - s) / u, BAND, False); d = trades(b, y); i = b.t.get_indexer(d.t0); j = b.t.get_indexer(d.t1)
        L.append(d.assign(inst=t, p0=b.o[i], p1=b.o[j], open=[k == b.n - 1 for k in j])); Q[t] = pd.DataFrame(dict(c=b.c, f=f, s=s, lo=s - BAND * u, hi=s + BAND * u), index=b.t)
    d = pd.concat(L); k = d.side * np.log(d.p1 / d.p0) - d.net; d["net_pct"] = 100 * (d.side * (d.p1 / d.p0 - 1) - k)      # % от цены входа, после издержек
    d["in_sigma"] = d.net / d.inst.map(SG)
    d[["inst", "t0", "t1", "side", "p0", "p1", "bars", "net_pct", "in_sigma", "mfe", "mae", "open"]].to_csv(RES / "deals_ema20_80_H4.csv", index=False, float_format="%.6g")
    g = d[d.t0 >= lib.OOS].groupby("inst").in_sigma.sum(); pick = [g.idxmax(), g.idxmin()]
    role = dict(zip(pick, ("лучший", "худший"))); pd.concat([Q[t].astype("float32").assign(inst=t, role=role.get(t, "")) for t in Q]).to_parquet(RES / "deals_lines.parquet")
    R = []
    for t in lib.CORE:                                  # вся система по дням: сигнал и чистый результат
        P, N = [], []
        for tf in COMBO:
            b = lib.load(t, tf); p = np.r_[0, canon(b, BAND)[:-1]]; r = np.r_[p[:-1] * np.diff(np.log(b.o)), 0] - (np.abs(np.diff(p, prepend=0)) + 2 * np.abs(p) * b.roll) * cost(b); k = b.t.normalize(); P.append(pd.Series(p, k).groupby(level=0).last()); N.append(pd.Series(r, k).groupby(level=0).sum())
        b = lib.load(t, "D1"); q = pd.DataFrame(dict(c=pd.Series(b.c, b.t), pos=sum(P) / 3, net=sum(N) / 3 * .03 / SG[t])); R.append(q.astype("float32").assign(inst=t))
    pd.concat(R).to_parquet(RES / "system_daily.parquet"); print(pick, d[d.t0 >= lib.OOS].groupby("inst").in_sigma.agg(["size", "sum"]).round(1).to_string())


if __name__ == "__main__":
    warnings.simplefilter("ignore"); np.seterr(all="ignore"); main()
