"""Дополнения к отчёту: эквиваленты ATR, ход цены по уровням ATR, вклад ATR в пробой, сделочные метрики, покрытие.

Системы таблиц contrib и metrics взяты из середины сетки (канал 50, трейлинг 5 ATR), а не по результату; «лучшее плато IS» — победитель
сетки до 2025 года. Портфель CORE, вес инструмента — 3% месячной волатильности. MFE и MAE — в ATR14 на входе: экстремумы баров до бара
выхода и сама цена выхода. Монте-Карло — перестановка сделок."""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import lib
import strat
from strat_analyze import sharpe, sigma

R = lib.RES; TF = ("M5", "M15", "H1", "H4"); PER = ("is", "post"); CORE = lib.CORE
MON = pd.period_range("2015-01", "2026-12", freq="M"); PRE = np.asarray(MON < pd.Period("2025-01"))
SYS = {"пробой 50 без ATR": ("sizing", dict(don=50, size="const", trail=np.inf, look=100)),
       "+ трейлинг 5 ATR": ("sizing", dict(don=50, size="const", trail=5, look=100)),
       "+ трейлинг и размер": ("sizing", dict(don=50, size="atr14", trail=5, look=100)),
       "+ трейлинг и сжатие": ("squeeze", dict(don=50, norm=250, pct=20, trail=5, hold=20)),
       "возврат от 3 ATR": ("meanrev", dict(sma=50, k=3, stop=4, filt="none"))}


def best(tf):
    s = pd.read_csv(R / "strategies_selected.csv"); s = s[(s.tf == tf) & (s.side == "LS")]; r = s.loc[s.plateau_grid.idxmax()]; return r.cls, json.loads(r.params)


def run(arg):
    """→ по каждой системе: таблица сделок и дневные ряды (вал, издержки base, сторон) в долях капитала."""
    t, tf = arg; b = lib.load(t, tf); cx = strat.Ctx(b); day = b.t.normalize(); u, ix = np.unique(day, return_inverse=True); cx.mon = ix.astype(np.int64); cx.months = u
    w = .03 / sigma(t); at = np.nan_to_num(cx.atr(14)); out = {}; rc = np.r_[0, np.cumsum(b.roll * (cx.tb + 1e-4) * 2)]
    for nm, (c, p) in {**SYS, "лучшее плато IS": best(tf)}.items():
        if p.get("trail") == np.inf:
            p = {**p, "trail": strat.INF}
        X, tl = strat.run(cx, c, p); X = X.sum(0); rows = []
        for a, z, d, acc, ew in tl:
            a, z = int(a), int(z); o = b.o[a]; x = d * acc / ew; hi = b.h[a:z].max() if z > a else o; lo = b.l[a:z].min() if z > a else o; f, g = ((hi - o, o - lo) if d > 0 else (o - lo, hi - o)); f, g = max(f / o, x * d, 0), max(g / o, -x * d, 0)
            cost = ew * (cx.tb[a] + cx.tb[z] + 2e-4 + rc[z] - rc[a + 1]) if z > a else ew * (2 * cx.tb[a] + 2e-4)
            rows.append((b.t[a], t, d, z - a, (acc - cost) * w, f * o / at[a - 1], g * o / at[a - 1]))
        out[nm] = pd.DataFrame(rows, columns="t inst dir bars ret mfe mae".split()), pd.DataFrame({"g": X[0] * w, "c": (X[1] * 1e-4 + X[2]) * w, "s": X[1]}, index=pd.DatetimeIndex(u))
    return t, tf, out


def ols(y, x):
    X = np.c_[np.ones(len(x)), x]; q, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ q; v = np.linalg.inv(X.T @ X) * (e @ e) / (len(y) - 2); return q[0] / np.sqrt(v[0, 0]), np.corrcoef(x, y)[0, 1]


def table(tf, Q):
    rng = np.random.default_rng(0); C, M, S = [], [], {}
    for nm in [*SYS, "лучшее плато IS"]:
        T = pd.concat(q[nm][0] for q in Q); K = {k: pd.concat([q[nm][1][k].rename(i) for i, q in enumerate(Q)], axis=1) for k in "gcs"}; mm = {k: np.nan_to_num(np.nanmean(np.stack([v.iloc[:, i].dropna().groupby(v.iloc[:, i].dropna().index.to_period("M")).sum().reindex(MON).to_numpy() for i in range(len(Q))]), 0)) for k, v in K.items()}
        n = mm["g"] - mm["c"]; S[nm] = n; ctl = S["пробой 50 без ATR"]; r = dict(tf=tf, system=nm, params=str(best(tf)) if nm.startswith("лучшее") else "", gross_is=sharpe(mm["g"][PRE]), sr_is=sharpe(n[PRE]), sr_oos=sharpe(n[120:132]), sr_ctrl=sharpe(n[132:]), sr_post=sharpe(n[~PRE]), stress_post=sharpe((mm["g"] - 2 * mm["c"])[~PRE]), sides=mm["s"].sum() / 12)
        if n is not ctl:
            for k, w in zip(PER, (PRE, ~PRE)):
                r[f"alpha_t_{k}"], r[f"corr_{k}"] = ols(n[w], ctl[w])
        C.append(r); D = (K["g"] - K["c"]).mean(axis=1)
        for win, a, z in (("IS", "2015", "2024"), ("2025–2026", "2025", "2026")):
            x = T[(T.t >= a) & (T.t < f"{int(z) + 1}")]; d = D[a:z]; d = d[d != 0]; v = x.ret.to_numpy() / len(Q); yr = (D[a:z].index[-1] - D[a:z].index[0]).days / 365.25; eq = d.cumsum(); dd = eq.cummax().clip(lower=0) - eq; pos, neg = v[v > 0], v[v < 0]; srt = np.sort(v)[::-1]; top = max(1, len(v) // 20); by = d.groupby(d.index.year).sum()
            run_ = pd.Series(d.index).groupby((~(dd > 0).to_numpy()).cumsum()).agg(lambda q: (q.max() - q.min()).days).max(); mc = [(lambda c: (np.maximum.accumulate(np.r_[0, c]) - np.r_[0, c]).max())(np.cumsum(rng.permutation(v))) for _ in range(500)]
            M.append(dict(tf=tf, system=nm, win=win, trades=len(v), year_pct=100 * d.sum() / yr, exp_bp=1e4 * x.ret.mean(), profit_factor=pos.sum() / -neg.sum(), win_rate=100 * (v > 0).mean(), payoff=pos.mean() / -neg.mean(), sharpe=np.sqrt(len(d) / yr) * d.mean() / d.std(), sortino=np.sqrt(len(d) / yr) * d.mean() / np.sqrt((np.minimum(d, 0) ** 2).mean()), maxdd_pct=100 * dd.max(), mc_dd95_pct=100 * np.quantile(mc, .95), dd_days=run_, bars_med=x.bars.median(), mfe_med=x.mfe.median(), mae_med=x.mae.median(), total_pct=100 * v.sum(), without_top5_pct=100 * srt[top:].sum(), years_pos=f"{int((by > 0).sum())} из {len(by)}"))
    return C, M, S


def systems():
    C, M, S = [], [], {}
    with ProcessPoolExecutor(3) as ex:
        Z = {(t, tf): o for t, tf, o in ex.map(run, [(t, tf) for tf in TF for t in CORE])}
    for tf in TF:
        c, m, s = table(tf, [Z[t, tf] for t in CORE]); C += c; M += m; S |= {f"{tf}|{k}": v for k, v in s.items()}
    pd.DataFrame(C).to_csv(R / "contrib.csv", index=False, float_format="%.4g"); pd.DataFrame(M).to_csv(R / "metrics.csv", index=False, float_format="%.4g"); pd.DataFrame(S, index=MON.astype(str)).astype("float32").to_parquet(R / "contrib_series.parquet")


def val_job(arg):
    """Ход за h баров по децилям перцентиля ATR: |ход| и ход со знаком в ATR·√h (обрезан на ±6: в редкие минуты почти без движения ATR близок к нулю), отклонение от среднего периода."""
    t, tf, seed = arg; b = lib.load(t, tf); b = b if seed < 0 else lib.mirror(b, np.random.default_rng(700 + seed)); a = lib.atr(b) / b.c; pc = lib.r_pct(np.log(a), 250); lo = np.log(b.o); per = np.asarray(b.t >= lib.OOS).astype(int); d = np.clip(np.floor(pc / 10), 0, 9); rows = []
    for h in (5, 20):
        y = np.full(b.n, np.nan); y[:-h - 1] = lo[h + 1:] - lo[1:-h]; z = np.clip(y / a / np.sqrt(h), -6, 6); q = np.r_[per[h + 1:], np.full(h + 1, -1)]
        for p in (0, 1):
            k = np.isfinite(z) & np.isfinite(pc) & (per == p) & (q == p) & (np.arange(b.n) > 300)
            if k.sum() > 300:
                g = pd.DataFrame({"d": d[k], "m": np.abs(y[k]) / np.abs(y[k]).mean() - 1, "s": z[k] - z[k].mean()}).groupby("d").agg(m=("m", "mean"), s=("s", "mean"), n=("s", "size")).reset_index(); rows.append(g.assign(inst=t, tf=tf, seed=seed, h=h, period=p))
    return pd.concat(rows)


def value():
    J = [(t, tf, s) for tf, k in (("M1", 1), ("M10", 4), ("H1", 10), ("D1", 20)) for t in CORE for s in range(-1, k)]
    with ProcessPoolExecutor(3) as ex:
        d = pd.concat(ex.map(val_job, J))
    d["kind"] = np.where(d.seed < 0, "рынок", "зеркало"); d.groupby(["tf", "h", "period", "kind", "d"]).agg(m=("m", "mean"), s=("s", "mean"), n=("n", "sum")).reset_index().to_csv(R / "value.csv", index=False, float_format="%.5g")


def equivalence():
    """R² между ln(ATR14 / цена) и другими мерами размаха внутри инструмента на IS, среднее по CORE."""
    rows = []
    for tf in ("M10", "H1", "D1"):
        for t in CORE:
            b = lib.load(t, tf); tr = lib.true_range(b.h, b.l, b.c); r = np.diff(np.log(b.c), prepend=np.log(b.c[0])); base = np.log(lib.smooth(tr, 14, 0) / b.c); L = lambda x: np.log(np.maximum(x, 1e-9))
            Q = {"EMA(27) от True Range": L(lib.smooth(tr, 27, 2) / b.c), "SMA(14) от True Range": L(lib.smooth(tr, 14, 1) / b.c), "SMA(27) от True Range": L(lib.smooth(tr, 27, 1) / b.c), "ATR(50)": L(lib.smooth(tr, 50, 0) / b.c), "ATR(5)": L(lib.smooth(tr, 5, 0) / b.c), "средний размах High − Low, 27 баров": L(lib.smooth(b.h - b.l, 27, 2) / b.c),
                 "среднее |ΔC|, 27 баров": L(lib.smooth(np.abs(np.diff(b.c, prepend=b.c[0])), 27, 2) / b.c), "стандартное отклонение доходностей, 27 баров": L(lib.r_mean_std(r, 27)[1])}
            for k, x in Q.items():
                m = np.isfinite(x) & np.isfinite(base) & (np.arange(b.n) > 300) & np.asarray(b.t < lib.OOS); rows.append((tf, t, k, np.corrcoef(x[m], base[m])[0, 1] ** 2))
    pd.DataFrame(rows, columns=["tf", "inst", "measure", "r2"]).groupby(["measure", "tf"]).r2.mean().reset_index().to_csv(R / "equivalence.csv", index=False, float_format="%.4f")


def coverage():
    import params
    c = json.loads((R / "counts.json").read_text()); M = json.loads((R / "strategy_meta.json").read_text()); g = pd.read_parquet(R / "param_ic.parquet"); g = g[g.stage == 1][["tf", "typ", "a", "b", "kind"]].drop_duplicates(); nc = sum(len(strat.grid(k)) for k in strat.GRID); fin = c["param_points"] - len(g); T = g.tf.nunique()
    nrm, fs = int((g.typ == "norm").sum()), int((g.typ == "fs").sum()); full_n = 249 * 491 * 4 * T; full_f = sum(1 for f in range(2, 51) for s in range(10, 251) if s > f) * 4 * T; sq = pd.read_csv(R / "strategy_surfaces.csv").query("side == 'LS'"); z = pd.read_csv(R / "strat_mirror_null.csv").groupby("tf").paths.first()
    rows = [("Период ATR 2–250 × окно нормировки 10–500 × 4 сглаживания", full_n, nrm, "частично", f"грубая сетка: {len(params.P)} периодов, {len(params.W)} окон; промежуточные значения не считались"),
            ("Быстрый ATR 2–50 × медленный 10–250 × 4 сглаживания", full_f, fs, "частично", "грубая сетка: 10 быстрых и 9 медленных периодов"), ("Уточнение вокруг лучшего плато IS", np.nan, fin, "завершён", "соседи ±15% и ±35% от центра плато"),
            ("Стратегии: конфигурация × Long / Short / вместе × таймфрейм", nc * 3 * 4, nc * 3 * 4, "завершён", "вся заявленная сетка девяти классов; промежуточные значения параметров не считались"), ("Уточнение вокруг победителей классов", np.nan, sum(m["n_local"] for m in M.values()), "завершён", ""),
            ("Поверхности: канал × множитель и период ATR × множитель", len(sq), len(sq), "завершён", "только H1 и H4, выход по трейлингу"), ("Ранговые связи: признак × цель × горизонт", np.nan, c["ic_tests"], "завершён", "на D1 нет горизонта 100: мало истории"),
            ("Причинная проверка направления", np.nan, len(pd.read_csv(R / "causal_tests.csv")), "завершён", ""), ("События: тренд, откат, пробой, флет", np.nan, c["event_tests"], "завершён", ""),
            ("Стратегии на зеркальном рынке", nc * 3, 40 * 9, "частично", "по 40 случайных конфигураций каждого класса, только H4 ({H4}), H1 ({H1}) и M15 ({M15} зеркал)".format(**z)),
            ("Фьючерсы на акции первого эшелона", np.nan, 0, "не выполнено", "нет в источнике котировок"), ("Полный перебор на зеркальном рынке, как для RSI", np.nan, 0, "не выполнено", "время счёта; удача перебора оценена через SPA, PBO и DSR"),
            ("Торговые гипотезы на M1 и M10", np.nan, 0, "не выполнено", "по заданию эти таймфреймы — только статистика; для двух эффектов посчитана сделка до издержек"), ("Реальные спред и глубина стакана", np.nan, 0, "не выполнено", "нет данных; издержки — допущение")]
    d = pd.DataFrame(rows, columns=["experiment", "theoretical", "tested", "status", "why_excluded"]); d.insert(3, "coverage_pct", 100 * d.tested / d.theoretical); d.to_csv(R / "coverage.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    warnings.simplefilter("ignore"); np.seterr(all="ignore")
    for f in sys.argv[1:] or ("equivalence", "value", "systems", "coverage"):
        globals()[f](); print(f, flush=True)
