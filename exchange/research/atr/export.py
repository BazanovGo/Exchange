"""Перенос итогов из рабочего каталога в results/ и сводка числа проверок."""
import json

import numpy as np
import pandas as pd

import lib
import strat

TFS = ("M5", "M15", "H1", "H4")


def main():
    for k, nm in (("sel", "strategies_selected"), ("wf", "walk_forward_cpcv"), ("abl", "ablation"), ("cls", "strategy_classes")):
        d = pd.concat(pd.read_parquet(lib.WORK / f"sa_{k}_{t}.parquet") for t in TFS)
        if k == "sel":                                    # поправка на число кандидатов: 4 таймфрейма × 9 классов × 3 стороны
            d["q_oos"] = lib.fdr_by(d.p_oos.to_numpy(), dep=True); d["q_ctrl"] = lib.fdr_by(d.p_ctrl.to_numpy(), dep=True)
        d.to_csv(lib.RES / f"{nm}.csv", index=False)
    pd.concat(pd.read_parquet(lib.WORK / f"instsel_{t}.parquet") for t in TFS).to_csv(lib.RES / "strategies_per_instrument.csv", index=False)
    pd.concat([pd.read_parquet(lib.WORK / f"sa_series_{t}.parquet") for t in TFS], axis=1).astype("float32").to_parquet(lib.RES / "strategy_series.parquet")
    s = pd.concat(pd.read_parquet(lib.WORK / f"sum_{t}.parquet") for t in TFS); s = s[s.who == "PORT"].drop(columns=[c for c in s if c.startswith("gross")] + ["who"])
    s.to_parquet(lib.RES / "grid_portfolio.parquet")      # вся грубая сетка: каждая конфигурация, IS / OOS / CTRL
    pd.DataFrame([{"cls": c, "cfg": i, "params": json.dumps(p)} for c in strat.GRID for i, p in enumerate(strat.grid(c))]).to_csv(lib.RES / "grid_params.csv", index=False)
    M = {t: json.loads((lib.WORK / f"sa_meta_{t}.json").read_text()) for t in TFS}; (lib.RES / "strategy_meta.json").write_text(json.dumps(M, indent=1, ensure_ascii=False))
    for k in ("ml", "shap", "inter", "rel"):
        f = [lib.WORK / f"{k}_{t}.csv" for t in ("M10", "H1", "D1")]; pd.concat(pd.read_csv(x) for x in f if x.exists()).to_csv(lib.RES / f"ml_{k}.csv", index=False)
    pd.concat(pd.read_csv(lib.WORK / f"{t}_rolls.csv").assign(inst=t) for t in lib.INST).to_csv(lib.RES / "rolls.csv", index=False)
    for f in lib.RES.glob("*.parquet"):
        print(f.name, round(f.stat().st_size / 1e6, 2), "МБ")
    ic, ev = pd.read_parquet(lib.RES / "ic.parquet"), pd.read_csv(lib.RES / "event_tests.csv"); n = sum(m["n_models"] + m["n_local"] for m in M.values())
    q = {"ic_tests": len(ic), "ic_confirmed": int(ic.confirmed.sum()), "event_tests": len(ev), "event_confirmed_directional": int((ev.confirmed & ~ev.volatility_only).sum()),
         "event_tests_directional": int((~ev.volatility_only).sum()), "strategy_models": n, "backtests": int(n * 8), "param_points": int(len(pd.read_parquet(lib.RES / "param_ic.parquet")[["tf", "typ", "a", "b", "kind"]].drop_duplicates()))}
    (lib.RES / "counts.json").write_text(json.dumps(q, indent=1)); print(q)


if __name__ == "__main__":
    np.seterr(all="ignore"); main()
