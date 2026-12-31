"""Раздел 7: депозиты 100 тыс. … 100 млн руб., целые контракты, условное ГО, потолок по объёму. Все деньги — сценарий."""
import sys

from vince_models import *

DEP = [1e5, 2.5e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2.5e7, 5e7, 1e8]
LOT, CUR, GO = CFG["contracts"]["lot"], CFG["contracts"]["currency"], CFG["contracts"]["margin_share"]
VSHARE = .01                                   # заявка не больше 1% типичного объёма бара


def fx():
    c = lambda a: pd.read_pickle(WORK / f"bars_{a}_D1.pkl").close.tz_localize(None); usd = c("Si") / 1000; d = pd.date_range(usd.index[0], usd.index[-1]); usd = usd.reindex(d).ffill(); cny = (usd / c("UCNY").reindex(d).ffill())
    return pd.DataFrame(dict(RUB=1.0, USD=usd, CNY=cny.bfill()))


@njit(cache=True)
def sim(day, tr, R, unit, pv, first, coef, reinv, go, notion, cap, liq, nd, integer, C0, gomult):
    """Проход по дням. Размер сделки фиксируется при входе от капитала на конец прошлого дня."""
    E = C0; eq = np.empty(nd); N = np.zeros(len(coef)); mg = np.empty(nd); lev = np.empty(nd); short = 0; zero = 0; capped = 0; calls = 0; made = 0; a = 0; tot = 0.0
    for d in range(nd):
        prev = E; b = a; used = 0.0; L = 0.0
        while b < len(day) and day[b] == d:                          # уже открытые позиции занимают обеспечение
            if not first[b]:
                k = tr[b]; used += N[k] * notion[b] * go[k] * gomult
            b += 1
        for i in range(a, b):
            k = tr[i]
            if first[i]:
                want = coef[k] * (prev if reinv else C0) if prev > 0 else 0.0
                n = np.floor(want + 1e-9) if integer else want
                if n > cap[k] and liq:
                    n = np.floor(cap[k]) if integer else cap[k]; capped += 1
                need = notion[i] * go[k] * gomult; free = max(prev - used, 0.0)
                if n * need > free:
                    m = np.floor(free / need) if integer else free / need
                    if m < n:
                        short += 1; n = m
                N[k] = n; zero += n == 0; made += 1; used += n * need; tot += n
            E += N[tr[i]] * R[i] * unit[tr[i]] * pv[i]; L += N[tr[i]] * notion[i]
        if used > prev:
            calls += 1
        mg[d] = used / prev if prev > 0 else 0; lev[d] = L / prev if prev > 0 else 0
        E = max(E, 0.0); eq[d] = E; a = b
    return eq, mg, lev, short, zero, capped, calls, made, tot


def prepare(T, F, o, t0, D):
    X = fx(); S = SYS if o == "PORT" else [o]; w = 1 / len(S); P = []; base = 0; M = []
    for s in S:
        for a in CORE:
            d = T[(T.system == s) & (T.asset == a)].set_index("n"); d = d[d.entry >= t0]
            if not len(d):
                continue
            p = F[s, a].attrs["parts"]; p = p[p.n.isin(d.index)].copy(); r = d.reset_index(); mp = dict(zip(r.n, r.index + base)); p["k"] = p.n.map(mp); p["cur"] = CUR[a]; p["lot"] = LOT[a]; p["price"] = p.n.map(d.price); P.append(p); isr = T[(T.system == s) & (T.asset == a) & (T.entry < OOS)]
            r["mean_rp"], r["mean_rk"] = isr.risk_pct.mean(), isr.risk.mean(); r["go"] = GO[a]; r["pv0"] = X[CUR[a]].reindex(r.entry.dt.normalize()).ffill().bfill().to_numpy() * LOT[a]; r["pvs"] = X[CUR[a]].asof(t0) * LOT[a] if t0 > X.index[0] else X[CUR[a]].iloc[0] * LOT[a]; M.append(r); base += len(r)
    P, M = pd.concat(P), pd.concat(M, ignore_index=True); off = pd.to_timedelta(np.array([0, 0, 0, 0, 0, 2, 1])[P.day.dt.dayofweek], unit="D"); P["wd"] = P.day + off; P = P.sort_values(["wd", "k", "day"], kind="stable"); days = pd.DatetimeIndex(np.sort(P.wd.unique())); P["d"] = days.get_indexer(P.wd); g = P.groupby(["d", "k"], as_index=False).agg(R=("R", "sum"), cur=("cur", "first"), lot=("lot", "first"), price=("price", "first")); g["first"] = ~g.k.duplicated()
    fxv = X.reindex(days, method="ffill").bfill(); g["pv"] = np.select([g.cur == c for c in ("RUB", "USD", "CNY")], [fxv[c].to_numpy()[g.d] for c in ("RUB", "USD", "CNY")]) * g.lot; g["notion"] = g.price * g.pv
    fit = window(D[o].index, "IS"); x = D[o].R.to_numpy(); _, q = returns(D[o], fit); sv = pd.Series(scale_vol(x, VOL / 252 ** .5), D[o].index).reindex(M.entry.dt.normalize(), method="ffill").bfill().to_numpy()
    risk = (M.risk * M.pv0).to_numpy(); C = {}
    for j, nm in enumerate(MODELS):
        C[nm] = w * (Q0 / (M.mean_rk * M.pvs).to_numpy() if j == 0 else Q0 / (M.mean_rp * M.price * M.pv0).to_numpy() if j == 1 else sv / risk if j == 3 else q[j] / risk)
    return g, M, C, days, risk


def run(a):
    o, t0, lab, mult = a; T, F = load(); D = streams(T, F); g, M, C, days, risk = prepare(T, F, o, t0, D); out, daily = [], {}
    A = [g.d.to_numpy(), g.k.to_numpy(), g.R.to_numpy(), M.risk.to_numpy(), g.pv.to_numpy(), g["first"].to_numpy()]; go = M.go.to_numpy(); no = g.notion.to_numpy(); cap = np.nan_to_num(VSHARE * M.bar_volume.to_numpy(), nan=0.); y = len(days) / 252
    for nm in MODELS:
        re = nm not in ("Fixed Contracts", "Fixed Risk")
        ideal = sim(*A, C[nm], re, go * 0, no, cap, False, len(days), False, 1e6, 1.0)[0]; ci = max(ideal[-1] / 1e6, 0) ** (1 / y) - 1
        for c0 in DEP if mult == 1 else [1e6, 1e7]:
            eq, mg, lev, sh, ze, ca, call, made, tot = sim(*A, C[nm], re, go, no, cap, True, len(days), True, c0, mult); fr = sim(*A, C[nm], re, go, no, cap, True, len(days), False, c0, mult)[0]; cf = max(fr[-1] / c0, 0) ** (1 / y) - 1; e = np.r_[c0, eq]; r = np.diff(e) / np.maximum(e[:-1], 1); cg = max(eq[-1] / c0, 0) ** (1 / y) - 1; idx = np.flatnonzero(eq >= 2 * c0); daily[nm, c0] = r
            out.append(dict(object=o, period=lab, go_mult=mult, model=nm, deposit=c0, final=eq[-1], cagr=cg, maxdd=dd(np.maximum(e, 0)).max(), min_equity=eq.min() / c0, avg_contracts=tot / max(made - ze, 1), skipped_share=ze / made, shortage_share=sh / made, liquidity_capped=ca / made, margin_mean=mg.mean(), margin_max=mg.max(), margin_call_days=call / len(days), leverage_mean=lev.mean(), leverage_max=lev.max(), years_to_double=(idx[0] + 1) / 252 if len(idx) else np.nan, cagr_no_limits=ci, cagr_fractional=cf, rounding_loss=cf - cg, limits_effect=cf - ci))
    return out, {(o, lab, mult, *k): v for k, v in daily.items()}, days, (o, lab)


def boot(a):
    k, r = a; rng = np.random.default_rng(SEED); I = block_index(len(r), 4000, 20, rng)[:, :252]; e = np.cumprod(np.maximum(1 + r[I], 0), 1); m = (1 - e / np.maximum.accumulate(np.maximum(e, 1), 1)).max(1); return dict(zip(("object", "period", "go_mult", "model", "deposit"), k)) | dict(p_dd50_1y=(m >= .5).mean(), p_half_1y=(e.min(1) <= .5).mean(), p_loss_1y=(e[:, -1] < 1).mean())


def main():
    t0, t1 = pd.Timestamp("2015-01-01"), OOS; J = [(o, t, l, 1.) for o in OBJ for t, l in ((t0, "ALL"), (t1, "2025-26"))] + [("PORT", t1, "2025-26", m) for m in (1.25, 1.5, 2., 3.)] + [(s, t1, "2025-26", m) for s in SYS for m in (1.25, 1.5, 2., 3.)]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as e:
        Z = list(e.map(run, J)); d = pd.DataFrame([x for z in Z for x in z[0]]); B = [(k, v) for z in Z for k, v in z[1].items() if k[2] == 1 and k[1] == "2025-26"]; d = d.merge(pd.DataFrame(list(e.map(boot, B, chunksize=20))), how="left", on=["object", "period", "go_mult", "model", "deposit"])
    d.to_csv(TAB / "11_deposits.csv", index=False, float_format="%.6g"); T, F = load(); X = fx(); R = []
    for (s, a), g in T[T.entry >= FIN].groupby(["system", "asset"]):
        pv = X[CUR[a]].reindex(g.entry.dt.normalize()).ffill().to_numpy() * LOT[a]; k = g.risk * pv; R.append(dict(system=s, asset=a, contract_value_rub=np.median(g.price * pv), margin_rub_scenario=np.median(g.price * pv) * GO[a], risk_R_rub=np.median(k), risk_R_p90=np.percentile(k, 90), worst_trade_rub=(g.R * k).min(), cost_per_round_trip_rub=np.median(g.cost * pv), bar_volume=g.bar_volume.median()))
    r = pd.DataFrame(R)
    for q in (.0025, .005, .01, .02):
        r[f"min_capital_risk_{100 * q:g}%"] = r.risk_R_p90 / q; r[f"min_capital_portfolio_{100 * q:g}%"] = r.risk_R_p90 / (q / len(SYS))
    r["max_capital_1%_risk"] = VSHARE * r.bar_volume * r.risk_R_rub / .01; r.to_csv(TAB / "12_min_capital.csv", index=False, float_format="%.6g")
    v = d[(d.object == "PORT") & (d.go_mult == 1) & d.model.isin(["ATR Sizing", "0.10 Optimal F", "0.25 Optimal F"])]; print(v[["period", "model", "deposit", "cagr", "cagr_no_limits", "cagr_fractional", "maxdd", "avg_contracts", "skipped_share", "shortage_share", "liquidity_capped", "margin_mean", "margin_max", "leverage_mean", "p_dd50_1y"]].round(3).to_string()); print(r.round(0).iloc[:, :9].to_string())


if __name__ == "__main__":
    main()
