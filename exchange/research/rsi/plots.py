"""Графики ноутбука RSI: каждая функция читает results/ и возвращает фигуру. Оформление — общее с исследованием ATR."""
import causal  # noqa: F401  (каталог rsi раньше atr)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from osc import RES as R
from osc import lib

import figures as AF  # noqa: E402  (../atr/figures.py)

B, O, T, Y, P, NUL, INK, MUT, DIV, SEQ, heat, sup = AF.B, AF.O, AF.T, AF.Y, AF.P, AF.NUL, AF.INK, AF.MUT, AF.DIV, AF.SEQ, AF.heat, AF.sup
KEEP = ("mom", "con", "zone", "azone", "momL", "momS", "conL", "conS"); TF4 = ("M5", "M15", "H1", "H4"); LV = np.arange(1, 100, 2)
MN = {"mom": "Следование: U↑ Long, L↓ Short", "con": "Контртренд: U↑ Short, L↓ Long", "zone": "Зоны: Long выше U, Short ниже L", "azone": "Зоны наоборот", "momL": "Следование, Long", "momS": "Следование, Short", "conL": "Контртренд, Long", "conS": "Контртренд, Short"}


def rd(f):
    return pd.read_parquet(R / f) if f.endswith("parquet") else pd.read_csv(R / f)


def _maps(tf, k="sr_is"):
    return np.load(R / f"maps_{tf}.npz")[k].astype(float) / 25


def _surf(ax, Z, lim, title, star=()):
    im = ax.imshow(Z.T, origin="lower", cmap=DIV, vmin=-lim, vmax=lim, extent=(0, 100, 0, 100), aspect="equal"); ax.plot([0, 100], [0, 100], color=INK, lw=.8, ls=":"); ax.set(title=title, xticks=range(0, 101, 25), yticks=range(0, 101, 25)); ax.grid(False)
    for u, w in star:
        ax.plot(u, w, "o", ms=6, mfc="none", mec=INK, mew=1.5)
    return im


def fig_maps(tf="H1", mech="mom", ns=(2, 5, 9, 14, 28, 56, 120, 250), lim=1.5):
    i = KEEP.index(mech); fig, ax = plt.subplots(2, len(ns), figsize=(2 * len(ns), 4.9), sharex=True, sharey=True)
    for r, (k, w) in enumerate((("sr_is", "IS"), ("sr_post", "2025–2026"))):
        M = _maps(tf, k)[i]
        for j, n in enumerate(ns):
            im = _surf(ax[r, j], M[n - 2], lim, f"n = {n}" if r == 0 else "", [(70, 30)])
        ax[r, 0].set_ylabel(f"{w}\nуровень L")
    for a in ax[1]:
        a.set_xlabel("уровень U")
    fig.colorbar(im, ax=ax, shrink=.8, pad=.01).set_label("Шарп после издержек", color=MUT); sup(fig, f"{tf}. {MN[mech]}: Шарп портфеля для всех U и L (кружок — 70/30, пунктир — U = L)"); return fig


def fig_mechs(tf="H1", n=14, lim=1.5):
    M = _maps(tf); fig, ax = plt.subplots(2, 4, figsize=(13, 6.8), sharex=True, sharey=True)
    for i, (a, k) in enumerate(zip(ax.ravel(), KEEP)):
        im = _surf(a, M[i, n - 2], lim, MN[k], [(70, 30)])
    for a in ax[1]:
        a.set_xlabel("U")
    for a in ax[:, 0]:
        a.set_ylabel("L")
    fig.colorbar(im, ax=ax, shrink=.8, pad=.01).set_label("Шарп IS после издержек", color=MUT); sup(fig, f"{tf}, RSI({n}): восемь механик на одной плоскости уровней"); return fig


def fig_period(mech="mom"):
    """Медиана и доля прибыльных по периоду, четыре ТФ."""
    i = KEEP.index(mech); fig, ax = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True); u, w = np.meshgrid(LV, LV, indexing="ij"); g = (u > w) & (u >= 55) & (w <= 45) & (u <= 90) & (w >= 10)
    for a, tf in zip(ax, TF4):
        for k, c, l in (("sr_is", B, "IS"), ("sr_post", O, "2025–2026")):
            M = _maps(tf, k)[i][:, g]; a.plot(np.arange(2, 251), np.median(M, 1), color=c, label=l); a.fill_between(np.arange(2, 251), *np.quantile(M, (.25, .75), axis=1), color=c, alpha=.15, lw=0)
        a.axhline(0, color=NUL, lw=1); a.axvline(14, color=MUT, lw=.8, ls=":"); a.set(title=tf, xscale="log", xlabel="период RSI", xticks=(2, 5, 14, 50, 250)); a.set_xticklabels((2, 5, 14, 50, 250)); a.minorticks_off()
    ax[0].set_ylabel("Шарп после издержек"); ax[0].legend(); sup(fig, f"{MN[mech]}. Медиана и квартили по U 55–90, L 10–45; пунктир — n = 14"); return fig


def fig_cd(tf="H1", mech="mom"):
    """Координаты C = (U+L)/2 и D = U−L, усреднение по периодам."""
    i = KEEP.index(mech); fig, ax = plt.subplots(1, 3, figsize=(14, 4)); u, w = np.meshgrid(LV, LV, indexing="ij"); c, d = (u + w) / 2, u - w
    for a, (x, y, t) in zip(ax, (((2, 10), "sr_is", "n 2–10, IS"), ((11, 40), "sr_is", "n 11–40, IS"), ((11, 40), "sr_post", "n 11–40, 2025–2026"))):
        M = _maps(tf, y)[i][x[0] - 2:x[1] - 1].mean(0); ci, di = np.clip(c // 5, 0, 19).astype(int), np.clip((d + 100) // 10, 0, 19).astype(int); s, k = np.zeros((20, 20)), np.zeros((20, 20)); np.add.at(s, (di, ci), M); np.add.at(k, (di, ci), 1); Z = np.where(k > 0, s / np.maximum(k, 1), np.nan)
        im = a.imshow(Z, origin="lower", cmap=DIV, vmin=-1, vmax=1, extent=(0, 100, -100, 100), aspect="auto"); a.axhline(0, color=INK, lw=.8, ls=":"); a.set(title=t, xlabel="центр C = (U + L) / 2"); a.grid(False)
    ax[0].set_ylabel("ширина D = U − L"); fig.colorbar(im, ax=ax, pad=.01).set_label("средний Шарп", color=MUT); sup(fig, f"{tf}. {MN[mech]} в координатах центра и ширины"); return fig


def fig_3d(tf="H1", mech="mom"):
    i = KEEP.index(mech); M = _maps(tf)[i]; ns = np.arange(2, 251); fig = plt.figure(figsize=(14, 4.8)); u, w = np.meshgrid(LV, LV, indexing="ij")
    for j, n in enumerate((5, 14, 50)):
        a = fig.add_subplot(1, 4, j + 1, projection="3d"); a.plot_surface(u, w, M[n - 2], cmap=DIV, vmin=-1.5, vmax=1.5, lw=0, rcount=50, ccount=50); a.set(title=f"n = {n}", xlabel="U", ylabel="L", zlim=(-2, 2)); a.view_init(28, -120)
    a = fig.add_subplot(1, 4, 4, projection="3d"); s = np.array([[M[n - 2, k, 49 - k] for k in range(50)] for n in ns[:80]]); x, y = np.meshgrid(LV, ns[:80]); a.plot_surface(x, y, s, cmap=DIV, vmin=-1.5, vmax=1.5, lw=0, rcount=60, ccount=50); a.set(title="симметричные линии L = 100 − U", xlabel="U", ylabel="период", zlim=(-2, 2)); a.view_init(28, -120)
    sup(fig, f"{tf}. {MN[mech]}: поверхность Шарпа IS"); return fig


def fig_null():
    d = rd("null_max.csv"); d = d[d.mirrors > 0]; fig, ax = plt.subplots(1, 2, figsize=(13, 3.9)); tf = [t for t in TF4 if t in set(d.tf)]
    for a, (x, y, z, t) in zip(ax, (("plateau", "mirror_mean", "mirror_max", "Лучшее плато Шарпа IS среди 8 механик, все n, U, L"), ("share_pos", "mirror_share_pos", None, "Доля прибыльных точек после издержек"))):
        q = d[(d.mech == "8 механик") & (d.geometry == "U > L")].set_index("tf").reindex(tf); p = np.arange(len(tf)); a.bar(p - .19, q[x], .34, color=B, label="рынок"); a.bar(p + .19, q[y], .34, color=NUL, label="зеркальный рынок (среднее)")
        if z:
            a.plot(p + .19, q[z], "_", color=INK, ms=16, label="максимум по зеркалам")
        a.set_xticks(p, tf); a.set_title(t); a.set_ylim(0, 1.4 * q[x].max()); a.legend(loc="upper left", ncol=3); a.grid(axis="x", visible=False)
    sup(fig, "Полный перебор против рынка без памяти направления"); return fig


def fig_value():
    d = rd("value_map.parquet"); d = d[(d.n == 14) & (d.h.isin([1, 5, 20, 100])) & (d.rsi.between(10, 85))]; fig, ax = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey="col")
    for j, tf in enumerate(("M1", "M10", "H1", "D1")):
        for r, h in enumerate((5, 20)):
            a = ax[r, j]
            for w, k, c, l in (("is", "рынок", B, "IS"), ("post", "рынок", O, "2025–2026"), ("is", "зеркало", NUL, "зеркало")):
                z = d[(d.tf == tf) & (d.h == h) & (d.win == w) & (d.kind == k) & (d["count"] > 300 * (tf != "D1") + 30)]; a.plot(z.rsi + 2.5, z.z, color=c, label=l, lw=2 if c != NUL else 1.5)
            a.axhline(0, color=MUT, lw=.7); a.set_title(f"{tf}, через {h} баров")
    for a in ax[1]:
        a.set_xlabel("RSI(14)")
    for a in ax[:, 0]:
        a.set_ylabel("ход, ATR·√h")
    ax[0, 0].legend(); sup(fig, "Что происходит после каждого значения RSI: отклонение хода от обычного"); return fig


def fig_cross():
    z = np.load(R / "cross_maps.npz"); fig, ax = plt.subplots(2, 4, figsize=(14, 6.4), sharex=True)
    for j, (tf, h) in enumerate((("M1", 4), ("M10", 1), ("H1", 4), ("D1", 4))):
        n = z[f"{tf}_n"]
        for r in (0, 1):
            a = ax[r, j]; im = a.pcolormesh(np.arange(1, 100), np.arange(len(n)), z[f"{tf}_t"][:, :, r, h] / 10, cmap=DIV, vmin=-6, vmax=6, shading="nearest", rasterized=True); k = [int(np.abs(n - v).argmin()) for v in (2, 14, 50, 250)]; a.set_yticks(k, n[k]); a.grid(False); a.set_title(f"{tf}, {'вверх' if r == 0 else 'вниз'}, через {causal.H[h]} б.")
    for a in ax[1]:
        a.set_xlabel("уровень RSI")
    for a in ax[:, 0]:
        a.set_ylabel("период RSI")
    fig.colorbar(im, ax=ax, pad=.01).set_label("t хода после пересечения (IS)", color=MUT); sup(fig, "Пересечение каждого уровня при каждом периоде"); return fig


def fig_pairs():
    z = np.load(R / "pairs.npz"); K = (("two", "быстрый и медленный RSI"), ("sma", "RSI и его SMA"), ("vel", "RSI и он же j баров назад"), ("asym", "AG(i) и AL(j)")); tf = "H4"; fig, ax = plt.subplots(2, 4, figsize=(14, 6.6), sharex=True, sharey=True)
    for j, (k, t) in enumerate(K):
        for r, w in enumerate(("is", "post")):
            if f"{k}_{tf}_{w}" in z:
                im = ax[r, j].imshow(z[f"{k}_{tf}_{w}"].T / 25, origin="lower", cmap=DIV, vmin=-1.5, vmax=1.5, extent=(2, 250, 2, 250)); ax[r, j].grid(False); ax[r, j].set_title(t if r == 0 else "")
    for a in ax[1]:
        a.set_xlabel("период i")
    for a, w in zip(ax[:, 0], ("IS", "2025–2026")):
        a.set_ylabel(f"{w}\nпериод j")
    fig.colorbar(im, ax=ax, shrink=.85, pad=.01).set_label("Шарп после издержек", color=MUT); sup(fig, f"{tf}: Long, когда первый ряд выше второго, иначе Short. Все пары периодов 2–250"); return fig


def fig_div():
    d = rd("divergence_summary.csv"); fig, ax = plt.subplots(1, 2, figsize=(14, 4)); c = list(d.cls.unique()); tf = [t for t in ("M10", "H1", "H4", "D1") if t in set(d.tf)]
    for a, (k, t) in zip(ax, (("mean_is", "IS"), ("mean_post", "2025–2026"))):
        M = np.array([[d[(d.tf == f) & (d.kind == q) & (d.cls == x)][k].iloc[0] for f in tf for q in ("рынок", "зеркало")] for x in c]); heat(a, M, c, [f"{f}\n{q}" for f in tf for q in ("рынок", "зерк.")], lim=.15, fmt="{:+.3f}", cbar="ход по сигналу, ATR·√h"); a.set_title(t)
    sup(fig, "Дивергенции: средний ход в сторону сигнала по всем 18 000 определений и 9 горизонтам"); return fig


def fig_variants(mech="mom"):
    """Лучшее плато каждого варианта осциллятора на IS и оно же после."""
    N = {"sma": "SMA", "ema": "EMA", "wma": "WMA", "hma": "HMA", "kama": "KAMA", "dema": "DEMA", "tema": "TEMA", "rma": "Уайлдер (обычный)"}
    d = rd("variants.csv"); d = d[d.mech == mech]; fig, ax = plt.subplots(1, 2, figsize=(14, 6.4))
    for a, tf in zip(ax, ("H1", "H4")):
        q = d[d.tf == tf].sort_values("plateau_is"); y = np.arange(len(q)); r = q[q.spec == "rma"].iloc[0]; a.hlines(y, q.plateau_is, q.plateau_post, color="#d9d9d9", lw=2, zorder=1); a.scatter(q.plateau_is, y, color=B, s=46, label="IS", zorder=2); a.scatter(q.plateau_post, y, color=O, s=46, label="2025–2026", zorder=2)
        a.axvline(r.plateau_is, color=B, lw=.9, ls=":"); a.axvline(r.plateau_post, color=O, lw=.9, ls=":"); a.axvline(0, color=MUT, lw=.7); a.set_yticks(y, [N.get(s, s.replace("src:", "цена: ").replace("pct:", "перцентиль ").replace("sm:", "EMA от RSI ").replace("stoch:", "StochRSI ")) for s in q.spec]); a.set(title=tf, xlabel="Шарп лучшего плато"); a.grid(axis="y", visible=False)
    ax[0].legend(loc="lower left"); sup(fig, f"{MN[mech]}. 23 варианта осциллятора: выбрано на IS → что стало потом"); return fig


def fig_ml():
    d = rd("ml_sets.csv"); g = {"up": "рост цены", "cont": "продолжение хода", "vol": "рост волатильности", "trend": "появление тренда"}; S = list(dict.fromkeys(d.set)); tf = [t for t in ("M10", "H1", "D1") if t in set(d.tf)]; fig, ax = plt.subplots(1, len(tf), figsize=(5 * len(tf), 6.4), sharey=True); ax = np.atleast_1d(ax)
    for a, f in zip(ax, tf):
        q = d[(d.tf == f) & d.win.isin(["oos", "ctrl"])].groupby(["set", "goal"]).auc.mean().unstack().reindex(S)[list(g)]; heat(a, q.to_numpy() - .5, S, [v.replace(" ", "\n") for v in g.values()], lim=.15, text=False); a.set_title(f)
        for i in range(q.shape[0]):
            for j in range(q.shape[1]):
                a.text(j, i, f"{q.iloc[i, j]:.3f}", ha="center", va="center", fontsize=8, color=INK if abs(q.iloc[i, j] - .5) < .09 else "white")
    sup(fig, "Предельная прогностическая способность: AUC вне выборки (среднее 2025 и 2026)"); return fig


def fig_candidates(tf="H4"):
    s = rd("candidate_series.parquet"); d = rd("candidates.csv"); fig, ax = plt.subplots(1, 2, figsize=(14, 4.2)); x = pd.date_range("2015-01-01", periods=144, freq="MS")
    for a, f in zip(ax, ("H1", "H4")):
        for k, l, c in ((f"{f}|классика|('con', 14, 70, 30)", "классика 70/30: ↓30 Long, ↑70 Short", O), (f"{f}|классика|('mom', 14, 70, 30)", "наоборот: ↑70 Long, ↓30 Short", B), (f"{f}|контроль|все 7 контролей", "пробой канала и EMA (без RSI)", NUL), (f"{f}|{d[(d.tf == f) & (d.group == 'IS-плато')].iloc[0].group}|{d[(d.tf == f) & (d.group == 'IS-плато')].iloc[0].system}", "лучшее плато IS", T)):
            a.plot(x, np.cumsum(s[k].fillna(0)) * 100, color=c, label=l)
        a.axvspan(x[120], x[-1], color="#f3f3f3", zorder=0); a.axhline(0, color=MUT, lw=.7); a.set_title(f); a.set_ylabel("накопленный результат, % капитала"); a.legend(loc="upper left")
    sup(fig, "Чистый результат портфеля шести инструментов. Серый фон — вне выборки"); return fig


def fig_life():
    h = rd("hazard.csv"); r = rd("reversion.csv"); fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for k, ls in (("рынок", "-"), ("зеркало", ":")):
        for tf, c in (("M10", B), ("H1", O), ("D1", T)):
            z = h[(h.tf == tf) & (h.kind == k)]; ax[0].plot(z.age, z.surv, ls=ls, color=c, label=f"{tf}, {k}"); ax[1].plot(z.age[3:], z.hazard[3:], ls=ls, color=c)
    ax[0].set(title="Доля фаз RSI14, доживших до возраста", xlabel="баров"); ax[1].set(title="Риск окончания фазы на данном баре", xlabel="возраст, баров"); ax[0].legend(fontsize=8)
    z = r[(r.kind == "рынок") & (r.per == "is") & (r.zone <= 80)].groupby(["tf", "zone"]).p_back.mean().unstack(0) * 100; q = r[(r.kind == "зеркало") & (r.per == "is") & (r.zone <= 80)].groupby(["tf", "zone"]).p_back.mean().unstack(0) * 100
    for tf, c in (("M10", B), ("H1", O), ("D1", T)):
        ax[2].plot(z.index, z[tf], color=c); ax[2].plot(q.index, q[tf], color=c, ls=":")
    ax[2].set(title="RSI вернулся к 50, а цена? % возвратов", xlabel="зона входа (и 100 − зона)", ylim=(40, 100)); sup(fig, "Жизненный цикл и возврат. Сплошная — рынок, точки — зеркало"); return fig


def fig_exits(tf="H4"):
    d = rd("exits.parquet"); d = d[(d.tf == tf) & (d.group == "sltp")]; E = (("mom14", "Следование ↑70/↓30"), ("con14", "Возврат ↑30/↓70"), ("don50", "Пробой канала 50"), ("rand", "Случайные входы")); fig, ax = plt.subplots(2, 4, figsize=(14, 6.4), sharex=True, sharey=True)
    for j, (e, t) in enumerate(E):
        for r, k in enumerate(("sr_is", "sr_post")):
            M = d[d.entry == e].pivot(index="p1", columns="p2", values=k); im = ax[r, j].imshow(M, origin="lower", cmap=DIV, vmin=-1.5, vmax=1.5); ax[r, j].grid(False); ax[r, j].set_title(f"{t}, {'IS' if r == 0 else '2025–2026'}"); p = (0, 8, 20, 40); ax[r, j].set_xticks(p, ["нет", "2", "5", "10"]); ax[r, j].set_yticks(p, ["нет", "2", "5", "10"])
    for a in ax[1]:
        a.set_xlabel("тейк-профит, ATR")
    for a in ax[:, 0]:
        a.set_ylabel("стоп, ATR")
    fig.colorbar(im, ax=ax, pad=.01, shrink=.85).set_label("Шарп после издержек", color=MUT); sup(fig, f"{tf}: стоп × тейк-профит (41 × 41) при разных входах"); return fig


def fig_synth():
    d = rd("synthetic.csv"); d = d[d.n == 14].pivot(index="kind", columns="mech", values="classic").reindex(d.kind.unique()); fig, ax = plt.subplots(figsize=(9, 3.4)); p = np.arange(len(d)); ax.barh(p - .19, d["mom"], .34, color=B, label="следование"); ax.barh(p + .19, d["con"], .34, color=O, label="контртренд"); ax.set_yticks(p, d.index); ax.invert_yaxis(); ax.axvline(0, color=MUT, lw=.8); ax.legend(); ax.grid(axis="y", visible=False); ax.set_xlabel("Шарп без издержек, 70/30, n = 14 (среднее 12 рядов)"); sup(fig, "Синтетические ряды: RSI зарабатывает только на том, что в ряд заложено"); return fig


def fig_filters(tf="H4"):
    d = rd("filters.csv"); d = d[d.tf == tf]; d["m"] = np.minimum(d.t_is, d.t_post); fig, ax = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    for a, (k, t) in zip(ax, (("t_is", "IS"), ("t_post", "2025–2026"))):
        M = d.pivot_table(index="filt", columns="entry", values=k, sort=False).drop("нет"); heat(a, M, M.index, M.columns, lim=3, fmt="{:+.1f}", fs=7.5); a.set_title(t)
    sup(fig, f"{tf}: улучшает ли фильтр среднюю сделку? t прироста против той же системы без фильтра"); return fig


def fig_coverage():
    d = rd("coverage.csv"); d = d[d.tested > 0].iloc[::-1]; fig, ax = plt.subplots(figsize=(12, .34 * len(d) + 1.2)); ax.barh(range(len(d)), d.tested, color=B, height=.62); ax.set_yticks(range(len(d)), d.experiment); ax.set_xscale("log"); ax.grid(axis="y", visible=False)
    for i, r in enumerate(d.itertuples()):
        ax.text(r.tested * 1.2, i, f"{r.tested:,.0f}".replace(",", " ") + f" · {r.coverage_pct:.0f}%", va="center", fontsize=8.5, color=MUT)
    ax.set_xlim(1e2, d.tested.max() * 60); ax.set_xlabel("проверено систем (логарифм)"); sup(fig, "Объём перебора и покрытие заявленного пространства"); return fig
