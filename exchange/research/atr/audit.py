"""Аудит данных: покрытие, роллы, шаг цены, сверка с котировками, уже лежащими в этом репозитории."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import lib


def one(t):
    for tf in lib.MIN:
        lib.load(t, tf)
    b = lib.load(t, "M1"); r = pd.read_csv(lib.WORK / f"{t}_rolls.csv")
    d = np.abs(np.diff(b.raw)); d = d[d > 1e-9]
    q = {"ticker": t, "first": b.t[0], "last": b.t[-1], "bars_m1": b.n, "days": b.t.normalize().nunique(),
         "rolls": len(r), "rolls_no_overlap": int((r.common_minutes == 0).sum()),
         "roll_gap_bp_median": float((r.ratio - 1).abs().median() * 1e4) if len(r) else 0,
         "tick": lib.TICK[t], "min_step": float(np.round(np.quantile(d, .001), 6)),
         "tick_bp_2025": float(lib.TICK[t] / np.median(b.raw[b.t >= lib.OOS]) * 1e4),
         "bars_is": int((b.t < lib.OOS).sum()), "bars_oos": int(((b.t >= lib.OOS) & (b.t < lib.CTRL)).sum()),
         "bars_ctrl": int((b.t >= lib.CTRL).sum()),
         "max_abs_m1_ret_pct": float(np.abs(np.diff(np.log(b.c))).max() * 100),
         "bad_ohlc": int(((b.h < np.maximum(b.o, b.c)) | (b.l > np.minimum(b.o, b.c))).sum())}
    old = lib.HERE.parents[2] / "data" / "raw" / "moex_algopack" / t.lower() / "1m"
    if old.is_dir():
        z = pd.concat(pd.read_csv(f, parse_dates=["begin"]) for f in old.glob("*.csv"))
        z = z.drop_duplicates("begin").set_index("begin").close
        # сравниваем минуты, где в обоих рядах активен один контракт: цена совпадает либо контракты разные
        j = pd.concat([z, pd.Series(b.raw, b.t)], axis=1, join="inner")
        same = np.isclose(j.iloc[:, 0], j.iloc[:, 1]).mean()
        q["share_equal_to_repo_quotes"] = float(same)
    return q


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        d = pd.DataFrame(ex.map(one, lib.INST))
    lib.RES.mkdir(exist_ok=True); d.to_csv(lib.RES / "data_audit.csv", index=False); print(d.T.to_string())
