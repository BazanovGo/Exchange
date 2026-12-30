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
