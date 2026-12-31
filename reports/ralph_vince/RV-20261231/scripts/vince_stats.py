"""Разделы 3–4: базовый бэктест, варианты издержек A–E, статистика и доверительные интервалы."""
from vince_core import *
from vince_math import *

REF = .01          # эталон: каждая сделка рискует 1% капитала (1 R = 3 ATR)


def system_day(F, s, assets=CORE):
    return weekday(pd.concat([pd.Series(F[s, a].to_numpy(), F[s, a].index) for a in assets], axis=1).fillna(0).sum(axis=1))


def years_of(d, t0=None, t1=None):
    return max(((t1 or d.exit.max()) - (t0 or d.entry.min())).days / 365.25, .1)


def ci(R, day, rng, m=4000):
    n = len(R); I = rng.integers(0, n, (m, n)) if n * m < 4e7 else rng.integers(0, n, (2000, n)); Y = R[I]; w = np.where(Y > 0, Y, 0).sum(1); l = -np.where(Y <= 0, Y, 0).sum(1); wr = (Y > 0).mean(1); pay = (w / (Y > 0).sum(1)) / (l / (Y <= 0).sum(1)); q = lambda v: np.percentile(v, [2.5, 97.5])
    B = day[block_index(len(day), 2000, 20, rng)]; sh = B.mean(1) / B.std(1) * 252 ** .5; e = np.cumprod(1 + REF * B, 1); md = (1 - e / np.maximum.accumulate(e, 1)).max(1); cg = e[:, -1] ** (252 / len(day)) - 1
    o = {}
    for k, v in dict(expectancy_R=Y.mean(1), profit_factor=w / l, win_rate=wr, payoff=pay, sharpe=sh, maxdd=md, cagr=cg).items():
        o[k + "_lo"], o[k + "_hi"] = q(v)
    o["p_mean_le0"] = (1 + (Y.mean(1) <= 0).sum()) / (len(Y) + 1); o["p_sharpe_le0"] = (1 + (sh <= 0).sum()) / (len(sh) + 1)
    return o


def main():
    rng = np.random.default_rng(SEED); T = pd.read_pickle(WORK / "trades.pkl"); F = pd.read_pickle(WORK / "flows.pkl"); rows = []; L = []
    for lv in "ABCDE":
        Tl, Fl = (T, F) if lv == "C" else book(lv)
        for s in SYS:
            D = system_day(Fl, s)
            for per in ("IS", "2025-26", "ALL"):
                d = Tl[(Tl.system == s) & Tl.asset.isin(CORE) & window(Tl.entry, per)].sort_values("exit"); x = D[window(D.index, per)].to_numpy()
                L.append(dict(level=lv, system=s, period=per, trades=len(d), points_note="по рынкам", net_pct_sum=100 * d.pct.sum(), expectancy_R=d.R.mean(), expectancy_pct=100 * d.pct.mean(), profit_factor=d.R[d.R > 0].sum() / -d.R[d.R <= 0].sum(), sharpe=sharpe(x), cagr_ref=daily_stats(REF * x)["cagr"], maxdd_ref=daily_stats(REF * x)["maxdd"]))
    pd.DataFrame(L).drop(columns="points_note").to_csv(TAB / "01_cost_levels.csv", index=False)
    for s in SYS + ["PORT"]:
        Ds = system_day(F, s) if s != "PORT" else sum(system_day(F, k).reindex(system_day(F, "SAR_H4").index, fill_value=0) for k in SYS) / len(SYS)
        for a in ["CORE"] + (ALL if s != "PORT" else []):
            base = T[(T.system == s if s != "PORT" else True) & (T.asset.isin(CORE) if a == "CORE" else T.asset == a)].sort_values("exit"); D = Ds if a == "CORE" else weekday(F[s, a])
            for per in ("IS", "OOS", "FINAL", "2025-26", "ALL"):
                d = base[window(base.entry, per)]; D1 = D[window(D.index, per)]; D1 = D1[D1.index >= d.entry.min().normalize()] if len(d) else D1
                if len(d) < 10:
                    continue
                x = D1.to_numpy(); o = dict(system=s, asset=a, period=per, points=d.net.sum() if a != "CORE" else np.nan, net_pct_sum=100 * d.pct.sum())
                y = max(len(x) / 252, .1); o |= trade_stats(d.R.to_numpy(), d.pct.to_numpy(), y, d); o |= daily_stats(REF * x, (x != 0).mean())
                if a == "CORE" or per in ("IS", "2025-26", "ALL"):
                    o |= ci(d.R.to_numpy(), x, rng)
                rows.append(o)
    r = pd.DataFrame(rows); r.to_csv(TAB / "02_statistics.csv", index=False)
    print(pd.DataFrame(L).query("period!='ALL'").pivot(index=["system", "period"], columns="level", values="sharpe").round(2).to_string())
    print(r[r.asset == "CORE"][["system", "period", "trades", "expectancy_R", "expectancy_R_lo", "expectancy_R_hi", "p_mean_le0", "profit_factor", "win_rate", "payoff", "sharpe", "sharpe_lo", "sharpe_hi", "cagr", "maxdd", "max_dd_days", "max_loss_streak", "top5pct_share", "breakeven_cost_bp_side", "actual_cost_bp_side"]].round(3).to_string())


if __name__ == "__main__":
    main()
