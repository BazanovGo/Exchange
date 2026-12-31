"""Графики ноутбука: каждая функция читает results/ и возвращает фигуру. Оформление общее с исследованиями ATR и RSI."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ma_core import RES as R
from ma_core import TFS, TYPES, lib  # noqa: F401

import figures as AF  # noqa: E402  (../atr/figures.py)

B, O, G, Y, P, NUL, INK, MUT, DIV, heat, sup = AF.B, AF.O, AF.T, AF.Y, AF.P, AF.NUL, AF.INK, AF.MUT, AF.DIV, AF.heat, AF.sup
MON = pd.period_range("2015-01", "2026-12", freq="M").to_timestamp(); E, Z, D = "набор EMA", "набор EMA + зона", "набор пробоев"; COMBO = "H1 + H4 + D1"
LEG = ["1–1,5", "1,5–2", "2–3", "3–4", "4–6", "6+"]; W2 = {"is": ("до 2025", B), "post": ("2025–2026", O)}


def rd(f):
    return pd.read_parquet(R / f) if f.endswith("parquet") else pd.read_csv(R / f)


def fig_example():
    q = rd("example.parquet"); fig, ax = plt.subplots(2, 1, figsize=(14, 6.4), sharex=True, height_ratios=(3, 1)); x = q.index
    ax[0].plot(x, q.c, color=INK, lw=1.1, label="цена"); ax[0].plot(x, q.f, color=B, lw=1.5, label="EMA 20"); ax[0].plot(x, q.s, color=O, lw=1.5, label="EMA 80"); lo, hi = ax[0].get_ylim()
    for a in ax:
        a.fill_between(x, 0, 1, where=q.y > 0, transform=a.get_xaxis_transform(), color=B, alpha=.09, lw=0, step="post"); a.fill_between(x, 0, 1, where=q.y < 0, transform=a.get_xaxis_transform(), color=O, alpha=.09, lw=0, step="post")
    ax[0].set_ylim(lo, hi); ax[0].legend(loc="upper left", ncol=3); ax[1].plot(x, q.e, color=INK, lw=1.4); ax[1].axhline(0, color=NUL, lw=1); ax[0].set_ylabel("цена, склейка"); ax[1].set_ylabel("результат, %"); sup(fig, "GOLD, D1: EMA 20 против EMA 80. Голубой фон — Long, оранжевый — Short"); return fig


def fig_legs():
    k = rd("legs_count.csv"); fig, ax = plt.subplots(1, 3, figsize=(14, 3.7), sharey=True)
    for a, tf in zip(ax, ("H1", "H4", "D1")):
        q = k[k.tf == tf].pivot_table(index="seed", columns="bin", values="size", fill_value=0); m = q.drop(-1); x = np.arange(6); a.bar(x - .2, q.loc[-1], .36, color=B, label="рынок"); a.bar(x + .2, m.mean(), .36, color=NUL, label="зеркала, среднее"); a.vlines(x + .2, m.quantile(.025), m.quantile(.975), color=INK, lw=1.2)
        for i in (4, 5):
            a.text(i - .2, q.loc[-1, i] + 3, f"{q.loc[-1, i]:.0f}", ha="center", fontsize=8.5); a.text(i + .2, m.quantile(.975)[i] + 3, f"{m.mean()[i]:.0f}", ha="center", fontsize=8.5, color=MUT)
        a.set_xticks(x, LEG); a.set(title=tf, xlabel="размер движения, месячных волатильностей")
    ax[0].set_ylabel("число движений, 6 рынков"); ax[0].legend(); sup(fig, "Крупных трендов на рынке больше, чем при случайном порядке знаков (черта — 95% зеркал)"); return fig


def fig_capture():
    g = rd("legs_capture.csv.gz"); g = g[(g.sys == "ema") & g.S.isin([20, 80, 320])]; fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for a, tf in zip(ax, ("H1", "H4", "D1")):
        for s, c in zip((20, 80, 320), (B, O, G)):
            for kd, ls in (("рынок", "-"), ("зеркало", ":")):
                q = g[(g.tf == tf) & (g.S == s) & (g.kind == kd)].groupby("bin")[["cap", "size"]].sum(); a.plot(range(6), 100 * q.cap / q["size"], color=c, ls=ls, lw=2 if ls == "-" else 1.3, marker="o" if ls == "-" else None, ms=5, label=f"S = {s}" if ls == "-" else None)
        a.axhline(0, color=INK, lw=1); a.set_xticks(range(6), LEG); a.set(title=tf, xlabel="размер движения, месячных волатильностей")
    ax[0].plot([], [], color=MUT, ls=":", label="то же на зеркалах"); ax[0].legend(); ax[0].set_ylabel("забрано от движения, %"); sup(fig, "Какую долю движения забирает EMA, до издержек"); return fig


def fig_tradeoff():
    c = rd("capture.csv"); c = c[~c.post & (c.sys == "ema")].groupby(["tf", "S"])[["big", "small", "capture", "lag_big"]].mean() * 100; fig, ax = plt.subplots(1, 4, figsize=(14, 3.7)); S = [10, 20, 40, 80, 160, 320]; x = np.arange(6)
    for a, tf in zip(ax, ("H1", "H4", "D1")):
        q = c.loc[tf].loc[S]; a.bar(x, q.big, .6, color=B, label="крупные движения (3+)"); a.bar(x, q.small.clip(upper=0), .6, color=O, label="мелкие движения"); a.bar(x, q.small.clip(lower=0), .6, bottom=q.big, color=O); a.plot(x, q.capture, "o-", color=INK, lw=1.4, ms=5, label="итог"); a.axhline(0, color=INK, lw=1); a.set_xticks(x, S); a.set(title=tf, xlabel="период медленной линии S", ylim=(-13, 24))
    ax[0].set_ylabel("% от всего пути цены, IS"); ax[0].legend(loc="upper left", fontsize=8)
    for tf, k in zip(("H1", "H4", "D1"), (B, O, G)):
        ax[3].plot(x, c.loc[tf].loc[S].lag_big, "o-", color=k, ms=5, label=tf)
    ax[3].set_xticks(x, S); ax[3].set(title="Опоздание в крупных движениях", xlabel="период S", ylabel="% движения до входа", ylim=(0, None)); ax[3].legend(); sup(fig, "Размен: быстрая линия меньше опаздывает, медленная больше теряет на мелких движениях"); return fig


def fig_events():
    e = rd("events.csv"); fig, ax = plt.subplots(2, 4, figsize=(14, 6.4)); LB = {"расстояние": ["0", "¼", "½", "1", "1½", "2", "3+"], "возраст": ["0", "0,1", "¼", "½", "1", "2", "4+"]}
    for r, w in enumerate(LB):
        for a, tf in zip(ax[r], ("M15", "H1", "H4", "D1")):
            q = e[(e.what == w) & (e.tf == tf) & (e.bin < 6)]; z = q[~q.post].set_index("bin"); a.fill_between(z.index, z.lo, z.hi, color=NUL, alpha=.35, lw=0, label="95% зеркал, до 2025")
            for p, (n, c) in ((False, W2["is"]), (True, W2["post"])):
                y = q[q.post == p].set_index("bin").market; a.plot(y.index, y, "o-", color=c, ms=5, label=n)
            a.axhline(0, color=INK, lw=.8); a.set_xticks(range(6), LB[w][:6]); a.set_title(tf); a.set_xlabel("расстояние до EMA, шагов" if r == 0 else "возраст сигнала, периодов S")
        ax[r, 0].set_ylabel("ход за S/2 баров, шагов")
    ax[0, 0].legend(fontsize=8); sup(fig, "Ход цены в сторону сигнала: сверху — по расстоянию до EMA, снизу — по времени с пересечения"); return fig


def _maps(tf):
    z = np.load(R / f"maps_{tf}.npz"); return {k: z[k].astype(float) if k not in ("P", "ij") else z[k] for k in z.files}


def _grid(z, k, t):
    m = len(z["P"]); M = np.full((m, m), np.nan); M[z["ij"][:, 1], z["ij"][:, 0]] = z[k][TYPES.index(t)]; return M


def _ticks(P, v):
    return [int(np.abs(np.array(P) - q).argmin()) for q in v]


def fig_heat(kind="EMA", lim=1.5):
    fig, ax = plt.subplots(2, 5, figsize=(14.5, 6.2), sharey="col")
    for j, tf in enumerate(TFS):
        z = _maps(tf); v = [1, 3, 10, 30, 100]; w = [3, 10, 30, 100, 250] + ([500] if tf != "D1" else [])
        for i, k in enumerate(("base_is", "base_post")):
            a = ax[i, j]; im = a.imshow(_grid(z, k, kind), origin="lower", cmap=DIV, vmin=-lim, vmax=lim, aspect="auto"); a.grid(False); a.set_xticks(_ticks(z["P"], v), v); a.set_yticks(_ticks(z["P"], w), w); a.set_title(tf if i == 0 else "")
        ax[1, j].set_xlabel("быстрая F")
    ax[0, 0].set_ylabel("до 2025\nмедленная S"); ax[1, 0].set_ylabel("2025–2026\nмедленная S"); fig.colorbar(im, ax=ax, shrink=.8, pad=.01).set_label("Шарп после издержек", color=MUT); sup(fig, f"{kind}: все пары F < S, портфель 6 рынков (левый край — цена против средней)"); return fig


def fig_3d(tf="H4", kind="EMA"):
    z = _maps(tf); fig = plt.figure(figsize=(14, 5)); x, y = np.meshgrid(np.log10(z["P"]), np.log10(z["P"]))
    for i, (k, t) in enumerate((("base_is", "до 2025"), ("base_post", "2025–2026"))):
        a = fig.add_subplot(1, 2, i + 1, projection="3d"); M = _grid(z, k, kind); a.plot_surface(x, y, M, cmap=DIV, vmin=-1.5, vmax=1.5, lw=0, rcount=80, ccount=80); a.set(title=t, xlabel="F", ylabel="S", zlabel="Шарп", zlim=(-1.5, 2)); a.set_xticks([0, 1, 2], [1, 10, 100]); a.set_yticks([0, 1, 2], [1, 10, 100]); a.view_init(30, -60)
    sup(fig, f"{tf}, {kind}: поверхность Шарпа после издержек"); return fig


def fig_types():
    t = rd("types.csv"); fig, ax = plt.subplots(1, 5, figsize=(14, 3.9), sharey=True); x = np.arange(len(TYPES))
    for a, tf in zip(ax, TFS):
        q = t[t.tf == tf].set_index("type").loc[list(TYPES)]
        a.hlines(x, q.mean_is, q.mean_post, color="#d5d5d5", lw=2)
        for k, (n, c) in W2.items():
            a.plot(q[f"mean_{k}"], x, "o", color=c, ms=7, mec="white", label=n)
        a.axvline(0, color=INK, lw=1); a.set_title(tf); a.set_xlabel("средний Шарп"); a.set_yticks(x, TYPES)
    ax[0].invert_yaxis(); ax[0].legend(fontsize=8, loc="lower left"); sup(fig, "Вид средней: среднее по всем парам периодов, после издержек"); return fig


def fig_horizon():
    h = rd("horizon.csv"); fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for a, (k, n) in zip(ax, (("zero_is", "до издержек, до 2025"), ("base_is", "после издержек, до 2025"), ("base_post", "после издержек, 2025–2026"))):
        for tf, c in zip(TFS, (P, Y, B, O, G)):
            q = h[(h.tf == tf) & (h.S >= 4)]; a.plot(q.days, q[k], color=c, label=tf)
        a.axhline(0, color=INK, lw=1); a.set(xscale="log", title=n, xlabel="период медленной линии, торговых дней", ylim=(-2.5, 1.9)); a.set_xticks([.1, 1, 10, 100], ["0,1", "1", "10", "100"]); a.minorticks_off()
    ax[0].set_ylabel("средний Шарп"); ax[0].legend(ncol=2); sup(fig, "Важна длина линии в днях, а не таймфрейм: среднее по всем видам и быстрым линиям"); return fig


def fig_luck():
    fig, ax = plt.subplots(1, 5, figsize=(14, 3.6)); m = rd("mirrors.csv"); m = m[m["agg"] == "среднее по видам"].set_index(["tf", "stat"]); K = (("gross_is", "все пары, до издержек"), ("net_is", "все пары, после"), ("plat_is", "лучшее плато"), ("net_post", "все пары, 2025–2026"))
    for a, tf in zip(ax, TFS):
        for i, (k, n) in enumerate(K):
            q = m.loc[(tf, k)]; a.plot([q.mirror_mean, q.q95], [i, i], color=NUL, lw=5, solid_capstyle="butt"); a.plot(q.mirror_max, i, "|", color=INK, ms=11); a.plot(q.market, i, "o", color=B, ms=8, mec="white")
        a.axvline(0, color=INK, lw=.8); a.set_yticks(range(4), [n for _, n in K] if tf == "M5" else []); a.set_ylim(3.5, -.5); a.set_title(f"{tf}, {int(q.mirrors)} зеркал"); a.set_xlabel("Шарп")
    sup(fig, "Рынок (точка) против зеркал: серое — от среднего до 95%, чёрточка — максимум зеркал"); return fig


def fig_scatter():
    fig, ax = plt.subplots(1, 5, figsize=(14, 3.4)); v = rd("validation.csv").set_index("tf")
    for a, tf in zip(ax, TFS):
        z = _maps(tf); x, y = z["base_is"].ravel(), z["base_post"].ravel(); lim = (np.quantile(x, .02) - .2, x.max() + .2); a.hexbin(x, y, gridsize=35, cmap=AF.SEQ, mincnt=1, bins="log", extent=(*lim, -3, 3)); a.plot(v.sr_is[tf], v.sr_post[tf], "o", color=O, ms=9, mec="white", clip_on=False, zorder=5); a.axhline(0, color=INK, lw=.8); a.axvline(0, color=INK, lw=.8); a.set(title=f"{tf}, ρ = {v.rho[tf]:.2f}".replace(".", ",").replace("-", "−"), xlabel="Шарп до 2025", xlim=lim, ylim=(-3, 3))
    ax[0].set_ylabel("Шарп 2025–2026"); sup(fig, "Каждая система: до 2025 года и после. Оранжевый кружок — выбранная по плато"); return fig


def filters():
    return pd.concat(rd(f"filters_{k}.csv") for k in ("M5", "M15", "D1_H4_H1"))


def fig_filters():
    f = filters(); f = f[(f.key != "base") & ~f.group.eq("сторона")]; K = f[f.tf == "H1"][["key", "group", "name"]]; fig, ax = plt.subplots(1, 5, figsize=(14.5, 9), sharey=True); y = np.arange(len(K))
    for a, tf in zip(ax, TFS):
        q = f[f.tf == tf].set_index("key").loc[K.key]; a.axvspan(-2, 2, color="#eeeeee", lw=0)
        for k, (n, c) in W2.items():
            a.plot(q[f"t_{k}"].clip(-8, 8), y, "o", color=c, ms=6, mec="white", label=n)
        a.axvline(0, color=INK, lw=.8); a.set(title=tf, xlabel="t прироста", xlim=(-8.6, 8.6))
    ax[0].set_yticks(y, [f"{g}: {n}" for g, n in zip(K.group, K.name)]); ax[0].invert_yaxis(); ax[0].legend(loc="upper left", fontsize=8); sup(fig, "Что добавляет каждый фильтр и выход к набору EMA (при равном риске; серое — не отличить от нуля; края обрезаны на 8)"); return fig


def fig_band():
    f = filters().set_index(["key", "tf"]); K = ["base", "band0.25", "band0.5", "band1"]; fig, ax = plt.subplots(1, 3, figsize=(14, 3.6)); x = np.arange(4)
    for tf, c in zip(TFS, (P, Y, B, O, G)):
        q = f.xs(tf, level="tf").loc[K]; ax[0].plot(x, q.sides, "o-", color=c, ms=5, label=tf); ax[1].plot(x, q.sr_is, "o-", color=c, ms=5); ax[2].plot(x, q.sr_post, "o-", color=c, ms=5)
    ax[0].set(yscale="log", title="Сделок-сторон в год на пару линий"); ax[1].set_title("Шарп до 2025"); ax[2].set_title("Шарп 2025–2026"); ax[0].legend(ncol=2, fontsize=8)
    for a in ax:
        a.set_xticks(x, ["нет", "¼", "½", "1"]); a.set_xlabel("ширина мёртвой зоны, шагов")
    for a in ax[1:]:
        a.axhline(0, color=INK, lw=.8)
    sup(fig, "Мёртвая зона вокруг линии: меньше сделок — выше результат там, где издержки велики"); return fig


def _eq(a, x, c, n, **k):
    a.plot(MON, x.cumsum() * 100, color=c, label=n, **k)


def fig_equity():
    s = rd("systems_series.parquet"); fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    for a, tf in zip(ax, (COMBO, "H1", "H4")):
        L = [(Z, B), (E, G), (D, O)] + ([("купить и держать", NUL)] if tf != COMBO else [])
        for n, c in L:
            _eq(a, s[f"{tf}|{n}"], c, n)
        if tf == COMBO:
            _eq(a, s["D1|купить и держать"], NUL, "купить и держать")
        a.axvspan(pd.Timestamp("2025-01-01"), MON[-1], color="#f3f3f3", zorder=0); a.axhline(0, color=INK, lw=.8); a.set_title(tf)
    ax[0].legend(fontsize=8.5); ax[0].set_ylabel("накоплено, % капитала"); sup(fig, "Портфель шести рынков после издержек (риск рынка — 3% в месяц; серый фон — 2025–2026)"); return fig


def fig_classic():
    d = rd("systems.csv"); N = list(d[d.tf == "H4"].system); fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    for i, (a, k, t) in enumerate(zip(ax, ("sr_is", "sr_post"), ("до 2025", "2025–2026"))):
        heat(a, d.pivot(index="system", columns="tf", values=k).loc[N, list(TFS)], N, TFS, lim=1.8, cbar="Шарп после издержек" if i else None); a.set_title(t)
    sup(fig, "Известные пары и наборы на пяти таймфреймах"); return fig


def fig_years():
    s = rd("systems_series.parquet"); i = rd("systems_inst.csv"); K = [f"{COMBO}|{Z}", f"{COMBO}|{E}", f"{COMBO}|{D}", f"H1|{Z}", f"H4|{Z}", f"D1|{Z}"]; fig, ax = plt.subplots(1, 2, figsize=(14.5, 3.6), width_ratios=(3, 2)); L = [k.replace("|", " · ") for k in K]
    heat(ax[0], 100 * s[K].to_numpy().T.reshape(len(K), 12, 12).sum(2), L, range(2015, 2027), fmt="{:+.0f}"); ax[0].set_title("Результат по годам, % капитала"); q = i.assign(k=i.tf + "|" + i.system).pivot(index="k", columns="inst", values="sr_post").loc[K, list(lib.INST)]; heat(ax[1], q, [""] * len(K), lib.INST, fmt="{:+.1f}", lim=2.5); ax[1].set_title("Шарп по рынкам, 2025–2026"); sup(fig, "Устойчивость во времени и по рынкам"); return fig


def fig_mirror():
    m = rd("systems_mirror.csv.gz"); fig, ax = plt.subplots(1, 2, figsize=(14, 3.6), sharey=True)
    for a, k, t in zip(ax, ("sr_is", "sr_post"), ("до 2025", "2025–2026")):
        q = m[(m.tf == COMBO) & (m.system == Z)]; a.hist(q[q.seed >= 0][k], 30, color=NUL); v = q[q.seed < 0][k].iloc[0]; a.axvline(v, color=B, lw=2.5); a.text(v, a.get_ylim()[1] * .95, " рынок", color=INK, va="top", ha="left"); a.set(title=t, xlabel="Шарп после издержек")
    ax[0].set_ylabel("зеркальных рынков"); sup(fig, f"{COMBO}, {Z}: рынок против {q.seed.max() + 1} историй без памяти"); return fig


def fig_trades():
    q = rd("trades_dist.csv"); t = rd("trades.csv").set_index(["tf", "system", "win"]); fig, ax = plt.subplots(1, 2, figsize=(14, 3.9))
    for tf, c in zip(("H1", "H4", "D1"), (B, O, G)):
        z = q[(q.tf == tf) & (q.system == Z) & (q.win == "is")]; ax[0].plot(100 * z.q, z.u, color=c, label=tf)
    ax[0].axhline(0, color=INK, lw=.8); ax[0].set(ylim=(-1.5, 5), xlabel="сделки от худшей к лучшей, %", ylabel="результат, месячных волатильностей", title="Результаты отдельных сделок, до 2025"); ax[0].legend(); x = np.arange(3); r = t.xs(Z, level="system").xs("is", level="win").loc[["H1", "H4", "D1"]]; m = r.total.abs()
    ax[1].bar(x - .2, r.top5 / m, .36, color=B, label="5% лучших сделок"); ax[1].bar(x + .2, r.rest / m, .36, color=O, label="остальные 95%"); ax[1].axhline(0, color=INK, lw=.8); ax[1].set_xticks(x, ["H1", "H4", "D1"]); ax[1].set(title="Вклад в общий итог (итог = 1)"); ax[1].legend(); sup(fig, "Вся прибыль — в редких больших сделках"); return fig


def deals():
    d = rd("deals_ema20_80_H4.csv"); d["t0"], d["t1"] = pd.to_datetime(d.t0), pd.to_datetime(d.t1); return d


def _signed(v, d=1):
    return f"{v:+.{d}f}".replace("-", "−").replace(".", ",")


def _lines(a, q):
    a.fill_between(q.index, q.lo, q.hi, color=Y, alpha=.22, lw=0, label="мёртвая зона"); a.plot(q.index, q.c, color=INK, lw=.9, label="цена"); a.plot(q.index, q.f, color=B, lw=1.5, label="EMA 20"); a.plot(q.index, q.s, color=O, lw=1.5, label="EMA 80")


def _deal(a, r, text=True, dy=0):
    a.plot([r.t0, r.t1], [r.p0, r.p1], color=AF.G if r.net_pct > 0 else AF.RED, lw=2, ls="--", zorder=4); a.plot(r.t0, r.p0, "^" if r.side > 0 else "v", color=AF.G if r.net_pct > 0 else AF.RED, ms=10, mec="white", zorder=5); a.plot(r.t1, r.p1, "o", color=INK, ms=5, mec="white", zorder=5)


def fig_anatomy():
    """Лучшая сделка пары на лучшем рынке: с неё видно все шаги правила."""
    d = deals(); q = rd("deals_lines.parquet"); q = q[q.role == "лучший"]; t = q.inst.iloc[0]; z = d[(d.inst == t) & (d.t0 >= "2025")]; r = z.loc[z.in_sigma.idxmax()]; w = q[r.t0 - pd.Timedelta(days=45):r.t1 + pd.Timedelta(days=20)]; fig, a = plt.subplots(figsize=(14, 5.6)); _lines(a, w); _deal(a, r); a.margins(x=.01); y0, y1 = a.get_ylim(); h = y1 - y0; a.set_ylim(y0 - .06 * h, y1 + .06 * h)
    k = dict(arrowprops=dict(arrowstyle="-", color=MUT, lw=1), fontsize=10, color=INK, ha="center", bbox=dict(fc="white", ec="none", pad=1.5)); m = w.loc[:r.t0]; x = m.index[(m.f > m.lo) & (m.f < m.hi)]; up = r.side > 0; g = w[r.t0:r.t1]; mid = g.index[len(g) // 2]
    if len(x):
        a.annotate("1. EMA 20 внутри зоны:\nпозицию не меняем", (x[len(x) // 2], w.s[x[len(x) // 2]]), xytext=(x[len(x) // 2], w.s[x[len(x) // 2]] + (.2 if up else -.2) * h), **k)
    a.annotate(f"2. EMA 20 вышла из зоны:\n{'Long' if up else 'Short'} по следующему открытию", (r.t0, r.p0), xytext=(r.t0 + pd.Timedelta(days=14), r.p0 + (.42 if up else -.42) * h), **k); a.annotate("3. Держим через откаты,\nбез тейк-профита", (mid, g.c[mid]), xytext=(mid, g.c[mid] + (-.27 if up else .27) * h), **k); a.annotate(f"4. EMA 20 вышла с другой стороны:\nпереворот, итог {_signed(r.net_pct)}%", (r.t1, r.p1), xytext=(r.t1 - pd.Timedelta(days=22), r.p1 + (-.25 if up else .25) * h), **k); a.set_ylabel("цена, склейка"); a.legend(loc="upper left", ncol=4); sup(fig, f"Правило на одной сделке: {t}, H4, EMA 20 / 80 (лучшая сделка пары за 2025–2026)"); return fig


def fig_deals():
    d = deals(); q = rd("deals_lines.parquet"); fig, ax = plt.subplots(2, 1, figsize=(14, 10.5))
    for a, role in zip(ax, ("лучший", "худший")):
        w = q[(q.role == role)]["2025":]; t = w.inst.iloc[0]; z = d[(d.inst == t) & (d.t1 >= "2025")]; _lines(a, w); a.margins(x=.01); lo, hi = a.get_ylim(); a.set_ylim(lo - .08 * (hi - lo), hi + .08 * (hi - lo)); h = a.get_ylim()[1] - a.get_ylim()[0]
        for i, r in enumerate(z.itertuples()):
            r = r if r.t0 >= w.index[0] else r._replace(t0=w.index[0], p0=float(w.c.iloc[0])); _deal(a, r); g = w[r.t0:r.t1]; top = i % 2 == 0; y = (g.c.max() + .035 * h) if top else (g.c.min() - .035 * h); a.text(r.t0 + (r.t1 - r.t0) / 2, y, f"{_signed(r.net_pct)}%", ha="center", va="bottom" if top else "top", fontsize=9, fontweight="bold", color=INK, bbox=dict(fc="white", ec="none", alpha=.8, pad=.8), zorder=6)
        a.set_title(f"{t}, {role} рынок пары: сделок {len(z)}, прибыльных {(z.net_pct > 0).sum()}, сумма {_signed(z.net_pct.sum(), 0)}% от цены входа"); a.set_ylabel("цена, склейка")
    for m, c, n in (("^", MUT, "вход в Long"), ("v", MUT, "вход в Short"), ("o", INK, "выход")):
        ax[0].plot([], [], m, color=c, ms=8, label=n)
    ax[0].plot([], [], "--", color=AF.G, label="сделка в плюсе"); ax[0].plot([], [], "--", color=AF.RED, label="сделка в минусе"); ax[0].legend(loc="upper left", ncol=3, fontsize=8.5); sup(fig, "Все сделки одной пары, EMA 20 / 80 на H4 с мёртвой зоной, 2025–2026 (результат после издержек)"); return fig


def fig_system(start="2025-01"):
    q = rd("system_daily.parquet"); I = list(dict.fromkeys(q.inst)); fig = plt.figure(figsize=(14, 12)); G = fig.add_gridspec(6, 2, height_ratios=(3, 1.5) * 3)
    for i, t in enumerate(I):
        z = q[q.inst == t][start:]; a = fig.add_subplot(G[2 * (i // 2), i % 2]); e = fig.add_subplot(G[2 * (i // 2) + 1, i % 2], sharex=a); a.pcolormesh(z.index, [0, 1], z.pos.to_numpy()[None, :-1], cmap=DIV, vmin=-1.3, vmax=1.3, transform=a.get_xaxis_transform(), alpha=.55, shading="flat", rasterized=True); a.plot(z.index, z.c, color=INK, lw=1.2); a.grid(False); a.tick_params(labelbottom=False); a.margins(x=0); a.set_ylim(z.c.min() * .96, z.c.max() * 1.04); s = 100 * z.net.cumsum(); a.set_title(f"{t}: {_signed(s.iloc[-1])}%"); e.fill_between(z.index, 0, z.pos, color=NUL, alpha=.6, lw=0, step="post"); e.set_ylim(-1.05, 1.05); e.set_yticks([-1, 0, 1], ["Short", "0", "Long"]); e.axhline(0, color=INK, lw=.7)
    sup(fig, "Вся система, 2025–2026: фон и нижняя полоса — позиция (красный — Short, синий — Long); в заголовке — результат рынка"); return fig


def fig_all_deals(t):
    """Все сделки EMA 20/80 на H4 на одном рынке: по полосе на два года, номера — как в списке сделок."""
    d = deals(); d = d[d.inst == t].reset_index(drop=True); q = rd("deals_lines.parquet"); q = q[q.inst == t]; Y0 = [y for y in range(2015, 2027, 2) if len(q[str(y):str(y + 1)]) > 50]; fig, ax = plt.subplots(len(Y0), 1, figsize=(15, 3.7 * len(Y0)), squeeze=False)
    for a, y in zip(ax[:, 0], Y0):
        w = q[str(y):str(y + 1)]; A, Z = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 2}-01-01"); _lines(a, w); lo, hi = a.get_ylim(); h = hi - lo; a.set_ylim(lo - .1 * h, hi + .1 * h); a.set_xlim(A, Z)
        for r in d[(d.t1 >= A) & (d.t0 < Z)].itertuples():
            c = AF.G if r.net_pct > 0 else AF.RED; a.plot([r.t0, r.t1], [r.p0, r.p1], color=c, lw=1.8, ls="--", zorder=4)
            if r.t0 >= A:
                up = r.side > 0; a.plot(r.t0, r.p0, "^" if up else "v", color=c, ms=8, mec="white", zorder=5); a.annotate(str(r.Index + 1), (r.t0, r.p0), xytext=(0, -9 if up else 9), textcoords="offset points", ha="center", va="top" if up else "bottom", fontsize=8.5, fontweight="bold", color=INK, bbox=dict(fc="white", ec="none", alpha=.75, pad=.4), zorder=6)
        a.set_title("–".join(dict.fromkeys(str(k) for k in (w.index[0].year, w.index[-1].year)))); a.set_ylabel("цена, склейка")
    a = ax[0, 0]; a.plot([], [], "^", color=MUT, ms=8, label="вход в Long"); a.plot([], [], "v", color=MUT, ms=8, label="вход в Short"); a.plot([], [], "--", color=AF.G, label="в плюсе"); a.plot([], [], "--", color=AF.RED, label="в минусе"); a.legend(loc="best", ncol=4, fontsize=8.5); sup(fig, f"{t}: все {len(d)} сделок EMA 20 / 80 на H4, прибыльных {(d.net_pct > 0).sum()}"); return fig
