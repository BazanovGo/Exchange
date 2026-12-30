"""Пример для графика: GOLD, D1, EMA 20 против EMA 80 с 2021 года."""
import numpy as np
import pandas as pd

from ma_core import RES, cost, hold_sign, lib, ma

b = lib.load("GOLD", "D1"); f, s = ma(b, 20, "EMA"), ma(b, 80, "EMA"); p = np.r_[0, hold_sign(f - s)[:-1]]
g = np.r_[p[:-1] * np.diff(np.log(b.o)), 0] - (np.abs(np.diff(p, prepend=0)) + 2 * np.abs(p) * b.roll) * cost(b)
q = pd.DataFrame(dict(c=b.c, f=f, s=s, y=p, g=g), index=b.t)["2021":].copy(); q["e"] = q.pop("g").cumsum() * 100
q.astype("float32").to_parquet(RES / "example.parquet")
