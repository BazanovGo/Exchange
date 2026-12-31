"""Сверка движка с опубликованными журналами проекта при исходных издержках (вариант A)."""
from vince_core import *


def main():
    T, F = book("A"); T.to_pickle(WORK / "trades_A.pkl"); pd.to_pickle(F, WORK / "flows_A.pkl"); R = []
    for s, folder in (("SAR_H4", "PSAR_H4"), ("SMA_H4", "SMA_H4"), ("BB_H4", "BB_OOS/H4_"), ("BB_H1", "BB_OOS/H1_"), ("EMA_H4", "MA_H4")):
        for a in ALL:
            u = folder.split("/"); f = AN / "notebooks" / u[0] / "trades" / ((u[1] if len(u) > 1 else "") + a + ".csv")
            if not f.exists():
                continue
            j = pd.read_csv(f); j["вход"] = pd.to_datetime(j["вход"]); d = T[(T.system == s) & (T.asset == a)]
            if s[:2] == "BB":
                d = d[d.entry >= j["вход"].min()]
            m = d.merge(j, left_on="entry", right_on="вход"); ref = [c for c in j if c.startswith("результат") and "% цен" in c][0]
            R.append(dict(system=s, asset=a, engine=len(d), journal=len(j), matched=len(m), max_abs_diff_pct=(m.pct * 100 - m[ref]).abs().max(), engine_mean_pct=d.pct.mean() * 100, journal_mean_pct=j[ref].mean()))
    r = pd.DataFrame(R); r.to_csv(TAB / "00_reconciliation.csv", index=False); print(r.round(4).to_string())
    Fd = pd.DataFrame({a: F["DON_H1", a] for a in ["BR", "NG", "GOLD", "Si", "MXI"]}).fillna(0)
    d = T[(T.system == "DON_H1") & (T.asset.isin(["BR", "NG", "GOLD", "Si", "MXI"]))]
    p = {a: weekday(g.groupby(g.exit.dt.normalize()).gross_pct.sum()) for a, g in d.groupby("asset")}
    print("DON Шарп до издержек, IS / 2025-26:", [round(sharpe(Fd[window(Fd.index, k)].mean(axis=1)), 2) for k in ("IS", "2025-26")], "публикация: 1.52 / 2.25 (равные доли, доходность)")
    R = []                                                                  # журнал EMA построен на другой склейке: сделки не совпадают один к одному, поэтому сравнивается сторона позиции по барам
    for a in CORE:
        j = pd.read_csv(AN / f"notebooks/MA_H4/trades/{a}.csv"); x = Bars(a, "H4"); p = np.zeros(len(x.t)); q = np.zeros(len(x.t))
        for v, w, s in zip(pd.to_datetime(j["вход"]), pd.to_datetime(j["выход"]), j["сторона"]):
            p[(x.t >= v) & (x.t < w)] = 1 if s == "Long" else -1
        d = T[(T.system == "EMA_H4") & (T.asset == a)]
        for r in d.itertuples():
            q[int(r.i):int(r.j)] = r.side
        m = (p != 0) & (q != 0); R.append(dict(asset=a, same_side_share=(p[m] == q[m]).mean(), overlap=m.mean(), journal_sum_pct=j["результат после издержек, % цены входа"].sum(), engine_sum_pct=100 * d.pct.sum()))
    r = pd.DataFrame(R); r.to_csv(TAB / "00_reconciliation_ema.csv", index=False); print(r.round(3).to_string())

if __name__ == "__main__":
    main()
