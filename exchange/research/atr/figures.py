"""Графики ноутбука. Каждая функция читает results/ и возвращает фигуру; расчётов здесь нет.

Цвета закреплены за сущностями: синий/оранжевый/бирюзовый — IS/OOS/CTRL (или первая, вторая, третья серия), серый — нулевой
рынок. Знаковые карты: красный — ниже нуля, синий — выше, серый — ноль."""
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import lib

R = lib.RES
B, O, T, Y, P, G, V, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
INK, MUT, GRID, NUL = "#191919", "#666666", "#e4e4e4", "#a3a3a3"
SEQ = LinearSegmentedColormap.from_list("seq", ["#eef5fe", "#cce3fd", "#7db5f3", "#257de0", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#9c1f20", "#ec4647", "#f6b3b3", "#ededed", "#a9cdf6", "#257de0", "#0e3d7e"])
WIN = {"is": ("IS, до 2025", B), "oos": ("OOS, 2025", O), "ctrl": ("CTRL, 2026", T)}
TF4 = ("M1", "M10", "H1", "D1")
CLS = {"trend": "Следование тренду (EMA)", "volbreak": "Пробой волатильности", "squeeze": "Сжатие → расширение", "meanrev": "Возврат к среднему",
       "exhaust": "Разворот после истощения", "falsebrk": "Ложный пробой", "switch": "Переключение по ATR", "exits": "Выходы по ATR", "sizing": "Размер по ATR"}
mpl.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.edgecolor": "#bdbdbd", "axes.labelcolor": MUT, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.color": MUT, "ytick.color": MUT, "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7,
                     "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2, "figure.dpi": 110, "figure.constrained_layout.use": True})


def rd(name):
    return pd.read_parquet(R / name) if name.endswith("parquet") else pd.read_csv(R / name)


def sup(fig, t):
    fig.suptitle(t, x=.01, ha="left", fontsize=12.5, fontweight="bold")


def heat(ax, M, rows, cols, cmap=None, lim=None, fmt="{:.2f}", fs=8, div=True, vmin=None, vmax=None, text=True, cbar=None):
    M = np.asarray(M, float)
    if div:
        lim = lim or np.nanquantile(np.abs(M), .98) or 1; im = ax.imshow(M, cmap=cmap or DIV, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    else:
        im = ax.imshow(M, cmap=cmap or SEQ, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(rows)), rows); ax.grid(False); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if text:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    c = im.cmap(im.norm(M[i, j])); ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=fs, color="white" if .299 * c[0] + .587 * c[1] + .114 * c[2] < .55 else INK)
    if cbar:
        cb = ax.figure.colorbar(im, ax=ax, shrink=.85, pad=.01); cb.set_label(cbar, color=MUT, fontsize=8.5); cb.outline.set_visible(False)
    return im


# ---------------------------------------------------------------- данные
def fig_data():
    a = rd("data_audit.csv"); c = rd("changepoints.csv"); c["start"], c["end"] = pd.to_datetime(c.start), pd.to_datetime(c.end)
    fig, ax = plt.subplots(2, 4, figsize=(14, 5.4), sharex=True)
    for x, t in zip(ax.flat, lib.INST):
        z = c[c.inst == t]
        for r in z.itertuples():
            x.plot([r.start, r.end], [r.natr_pct] * 2, color=B, lw=2.4, solid_capstyle="butt")
        x.set_title(f"{t}: M1-баров {a[a.ticker == t].bars_m1.iloc[0] / 1e6:.2f} млн"); x.set_yscale("log"); x.yaxis.set_major_formatter(lambda v, _: f"{v:g}"); x.yaxis.set_minor_formatter(mpl.ticker.NullFormatter()); x.axvspan(lib.OOS, pd.Timestamp("2026-12-15"), color="#f3f3f3", zorder=0)
        x.set_yticks([.5, 1, 2, 5, 10]); x.set_ylim(.25, 14)
    sup(fig, "Кусочно-постоянный уровень дневного ATR/C, % (точки изменения PELT); серая область — OOS и CTRL"); return fig


# ---------------------------------------------------------------- прогноз
def fig_ic_vol():
    w = rd("ic.parquet"); w = w[w.target == "rv"]; H = [1, 5, 20, 50]
    fs = w[(w.tf == "H1") & (w.h == 20)].assign(a=lambda d: d.ic_is.abs()).sort_values("a", ascending=False).feature.tolist()
    fig, ax = plt.subplots(1, 4, figsize=(14, 10), sharey=True)
    for x, tf in zip(ax, TF4):
        z = w[w.tf == tf].pivot(index="feature", columns="h", values="ic_is").reindex(index=fs, columns=H)
        heat(x, z, [f + ("" if f in lib.ATR_FEATURES else "  ·база") for f in fs], H, lim=.6, fs=7.5); x.set_title(tf); x.set_xlabel("горизонт, баров")
    sup(fig, "Ранговый IC признака с будущей реализованной волатильностью, IS (средний по 6 инструментам и месяцам)"); return fig


def fig_causal():
    d = rd("causal_tests.csv"); d = d[(d.target == "cont")]; fs = d[(d.tf == "M1") & (d.h == 3)].sort_values("b_is").feature.tolist(); H = [1, 2, 3, 5, 10, 20, 50]
    fig, ax = plt.subplots(1, 4, figsize=(14, 10), sharey=True)
    for x, tf in zip(ax, TF4):
        q = d[d.tf == tf]; z = q.pivot(index="feature", columns="h", values="b_is").reindex(index=fs, columns=H); ok = q.pivot(index="feature", columns="h", values="confirmed").reindex(index=fs, columns=H)
        im = heat(x, z, [f + ("" if f in lib.ATR_FEATURES else "  ·база") for f in fs], H, lim=.2, text=False); x.set_title(f"{tf}: подтверждено {int(q.confirmed.sum())} из {len(q)}"); x.set_xlabel("горизонт, баров")
        for i in range(len(fs)):
            for j in range(len(H)):
                if ok.iloc[i, j] is True or ok.iloc[i, j] == True:  # noqa: E712
                    x.text(j, i, "●", ha="center", va="center", fontsize=8, color=INK)
    cb = fig.colorbar(im, ax=ax, shrink=.5, pad=.01); cb.outline.set_visible(False); cb.set_label("наклон: изменение хода по тренду, ATR·√h, от 0 до 100-го перцентиля", color=MUT)
    sup(fig, "Продолжение хода против состояния ATR (причинные перцентили, минус зеркальный рынок); ● — подтверждено на OOS и CTRL"); return fig


def _dec(tf, f, col, h=None, norm=False):
    s = STATES(); s = s[(s.tf == tf) & (s.feature == f) & s.inst.isin(lib.CORE) & (s.decile >= 0)]; s = s if h is None else s[s.h == h]
    return s.groupby(["period", "h", "decile"])[col].mean()


_S = {}


def STATES():
    if "s" not in _S:
        _S["s"] = rd("states.parquet")
    return _S["s"]


def fig_cond_prob(f="atr_pct250"):
    s = STATES(); s = s[s.inst.isin(lib.CORE)]; u = s[s.decile == -1].set_index(["inst", "tf", "period", "h"])
    fig, ax = plt.subplots(3, 4, figsize=(14, 8.4), sharex=True, sharey=True); H = list(lib.HORIZONS)
    for i, (c, nm, k) in enumerate((("p_up", "P(рост) − безусловная", 100), ("p_cont", "P(продолжение хода 20) − безусловная", 100), ("rv_bp", "RV к безусловной − 1", 100))):
        for j, tf in enumerate(TF4):
            z = s[(s.tf == tf) & (s.feature == f) & (s.decile >= 0) & (s.period == 0)]; b = z.join(u[c].rename("u"), on=["inst", "tf", "period", "h"])
            b["d"] = (b[c] / b.u - 1) * k if c == "rv_bp" else (b[c] - b.u) * k; m = b.groupby(["h", "decile"]).d.mean().unstack().reindex(H)
            im = heat(ax[i, j], m, H, range(1, 11), lim=40 if c == "rv_bp" else 4, fmt="{:+.0f}" if c == "rv_bp" else "{:+.1f}", fs=6.8)
            if i == 0:
                ax[i, j].set_title(tf)
            if i == 2:
                ax[i, j].set_xlabel("дециль перцентиля ATR")
        ax[i, 0].set_ylabel(nm.replace(" − ", "\n− ") + (", %" if c == "rv_bp" else ", п.п."), fontsize=9)
    sup(fig, "Карты условных вероятностей на IS: отличие от безусловного уровня по децилям ATR-перцентиля и горизонтам (строки)"); return fig


def fig_potential():
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.8)); s = STATES(); s = s[s.inst.isin(lib.CORE) & (s.feature == "natr") & (s.decile >= 0) & (s.h == 20) & (s.tf == "H1")]
    for p, (nm, c) in enumerate(WIN.values()):
        z = s[s.period == p].groupby("decile")[["rv_bp", "mfe", "mae", "p_abs"] if "p_abs" in s else ["rv_bp", "mfe", "mae"]].mean(); k = np.arange(1, 11)
        ax[0].plot(z.index + 1, z.rv_bp / 100, color=c, marker="o", ms=4, label=nm); ax[1].plot(z.index + 1, z.mfe, color=c, marker="o", ms=4); ax[2].plot(z.index + 1, z.mfe - z.mae, color=c, marker="o", ms=4)
        t = rd("touch.parquet"); t = t[(t.tf == "H1") & (t.feature == "atr_pct250") & t.inst.isin(lib.CORE) & (t.period == p) & np.isclose(t.k, 3)].groupby("decile")[["p_with", "p_against"]].mean(); ax[3].plot(t.index + 1, t.mean(axis=1) * 100, color=c, marker="o", ms=4)
    ax[2].axhline(0, color=NUL, lw=1); ax[0].legend(); [a.set_xlabel("дециль ln(ATR/C)") for a in ax[:3]]; ax[3].set_xlabel("дециль перцентиля ATR")
    for a, n in zip(ax, ("RV за 20 баров, %", "MFE за 20 баров, в ATR", "MFE − MAE, в ATR", "P(ход ≥ 3 ATR за 100 баров), %")):
        a.set_title(n)
    sup(fig, "Потенциал движения против уровня ATR, H1: масштаб хода предсказуем, перевес в сторону тренда — нет"); return fig


def fig_touch():
    t = rd("touch.parquet"); t = t[(t.feature == "atr_pct250") & t.inst.isin(lib.CORE) & (t.period == 0)]; K = [.5, 1, 2, 3, 5, 7, 10]
    fig, ax = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey=True)
    for j, tf in enumerate(TF4):
        z = t[t.tf == tf].copy(); z["pt"] = (z.p_with + z.p_against) * 50; z["win"] = z.p_with_first / (z.p_with_first + z.p_against_first) * 100 - 50
        a = z.groupby(["k", "decile"]); m = a.pt.mean().unstack(); m = m[[any(np.isclose(k, K)) for k in m.index]]; q = a.win.mean().unstack().loc[m.index]
        heat(ax[0, j], m, K, range(1, 11), div=False, vmin=0, vmax=100, fmt="{:.0f}", fs=7.5); heat(ax[1, j], q, K, range(1, 11), lim=6, fmt="{:+.1f}", fs=7); ax[0, j].set_title(tf); ax[1, j].set_xlabel("дециль перцентиля ATR")
    ax[0, 0].set_ylabel("уровень, ATR\nP(касание за 100 баров), %"); ax[1, 0].set_ylabel("уровень, ATR\nP(по тренду раньше) − 50, п.п.")
    sup(fig, "Достижение уровней 0,5–10 ATR: вероятность касания и какая сторона касается первой (IS)"); return fig


def fig_dist():
    h = rd("return_hist.parquet"); h = h[h.inst.isin(lib.CORE) & (h.win == "is")]; e = np.linspace(-6, 6, 61); c = (e[1:] + e[:-1]) / 2
    fig, ax = plt.subplots(2, 3, figsize=(14, 6.4), sharex=True)
    for i, tf in enumerate(("H1", "M10")):
        for j, k in enumerate((1, 10, 50)):
            a = ax[i, j]
            for s, (n, col) in enumerate((("ATR-перцентиль < 20", B), ("20–80", O), ("> 80", T))):
                z = h[(h.tf == tf) & (h.h == k) & (h.state == s)].groupby("bin").n.sum(); y = z / z.sum() / .2; a.plot(c, np.maximum(y, 1e-6), color=col, lw=1.8, label=n)
            a.plot(c, np.exp(-(c / .74) ** 2 / 2) / .74 / np.sqrt(2 * np.pi), color=NUL, lw=1.2, ls="--", label="нормальное, σ = 0,74"); a.set_yscale("log"); a.set_ylim(3e-5, 2); a.set_title(f"{tf}, горизонт {k}")
    ax[0, 0].legend(fontsize=8); [a.set_xlabel("ход / (ATR·√h)") for a in ax[1]]; ax[0, 0].set_ylabel("плотность, лог."); ax[1, 0].set_ylabel("плотность, лог.")
    sup(fig, "Распределения будущих ходов по состоянию ATR (IS, 6 инструментов): после сжатия хвосты в единицах ATR толще"); return fig


def fig_mfe_mae():
    J = rd("mfe_mae_hist.parquet"); J = J[(J.tf == "H1") & (J.win == "is")]; fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, sharex=True)
    for a, s, n in zip(ax, range(3), ("ATR-перцентиль < 20", "20–80", "> 80")):
        z = J[J.state == s]; M = np.zeros((32, 32)); M[z.mae, z.mfe] = z.n; M /= M.sum(); im = a.imshow(np.log10(np.where(M > 0, M, np.nan)), origin="lower", extent=(0, 8, 0, 8), cmap=SEQ, vmin=-5, vmax=-1.7)
        x = np.arange(32) / 4 + .125; mf, ma = (M.sum(0) * x).sum(), (M.sum(1) * x).sum(); a.plot([0, 8], [0, 8], color=NUL, lw=1, ls="--"); a.plot(mf, ma, "o", color=O, ms=9, mec="white"); a.annotate(f"средние\nMFE {mf:.2f}, MAE {ma:.2f}", (mf, ma), (4.4, 1.2), fontsize=9, arrowprops=dict(arrowstyle="-", color=MUT)); a.set_title(n); a.grid(False); a.set_xlabel("MFE за 10 баров, ATR")
    ax[0].set_ylabel("MAE за 10 баров, ATR"); cb = fig.colorbar(im, ax=ax, shrink=.85, pad=.01); cb.set_label("lg доли наблюдений", color=MUT); cb.outline.set_visible(False)
    sup(fig, "Совместное распределение MFE и MAE в сторону текущего хода, H1, IS: симметрично при любом ATR"); return fig


def fig_vol_forecast():
    v = rd("vol_forecast.csv"); v = v[v.inst.isin(lib.CORE) & ~v.model.str.startswith("DM")]; M = ["RW", "EWMA", "ATR", "ATR3", "HAR", "HAR+ATR"]; fig, ax = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
    for a, h in zip(ax, (1, 5, 20)):
        z = v[v.h == h].groupby(["model", "win"]).r2.mean().unstack().loc[M]
        for i, (w, (n, c)) in enumerate(WIN.items()):
            a.plot(z[w], np.arange(6) + (i - 1) * .18, "o", color=c, ms=7, label=n)
        a.set_yticks(range(6), M); a.set_title(f"горизонт {h} дн."); a.set_xlabel("R² прогноза ln RV")
    ax[0].legend(loc="lower left"); ax[0].invert_yaxis(); sup(fig, "Прогноз дневной реализованной волатильности: ATR сопоставим с HAR и немного дополняет его"); return fig


# ---------------------------------------------------------------- тренды, флеты
def fig_mirror():
    f = rd("trend_flat_vs_mirror.csv"); f = f[f.inst == "CORE"]
    M = {"over_mean": "Средний ход тренда сверх θ", "p_over2": "P(ход > 2θ сверх порога)", "total_mean": "Средний итог тренда, θ", "brk_true": "P(истинный пробой канала 50)", "pull": "P(возобновление после отката 0,5θ)", "rev_g": "Средний результат возврата к SMA20, ATR"}
    fig, ax = plt.subplots(2, 3, figsize=(14, 6))
    for a, (m, n) in zip(ax.flat, M.items()):
        z = f[f.metric == m].set_index("tf").loc[list(TF4)]; x = np.arange(4); a.errorbar(x, z.null, 1.96 * z.null_sd, fmt="s", color=NUL, ms=6, capsize=4, label="зеркальный рынок, 95%"); a.plot(x, z.real, "o", color=B, ms=8, label="рынок")
        for i, (r, q, s) in enumerate(zip(z.real, z.z, z.null_sd)):
            a.annotate(f"z = {q:+.1f}", (i, r), (8, 5), textcoords="offset points", fontsize=8.5, color=MUT)
        a.set_xticks(x, TF4); a.set_xlim(-.4, 3.6); a.set_title(n)
    ax[0, 0].legend(fontsize=8); sup(fig, "Есть ли тренды вообще: рынок против зеркального рынка с тем же ATR. На M1 — возврат, на D1 — трендовость"); return fig


def fig_trend_survival():
    s = rd("trend_survival.csv"); fig, ax = plt.subplots(2, 4, figsize=(14, 6))
    for j, tf in enumerate(TF4):
        for i, (ax_, lab) in enumerate((("over", "ход сверх порога, θ"), ("bars", "длительность, баров"))):
            for k, (n, c) in enumerate((("ATR низкий", B), ("средний", O), ("высокий", T))):
                z = s[(s.tf == tf) & (s.axis == ax_) & (s.tercile == k)]; ax[i, j].step(z.x, z.S, where="post", color=c, label=n)
            ax[i, j].set_yscale("log"); ax[i, j].set_ylim(.003, 1.1); ax[i, j].set_xlabel(lab); ax[i, j].set_title(tf)
            if ax_ == "bars":
                ax[i, j].set_xscale("log")
            else:
                x = np.arange(0, 6.1, .25); ax[i, j].plot(x, np.exp(-x), color=NUL, ls="--", lw=1.2, label="exp(−x), мартингал")
    ax[0, 0].legend(fontsize=8); ax[0, 0].set_ylabel("P(дальше)"); ax[1, 0].set_ylabel("P(дольше)"); sup(fig, "Выживаемость трендов по терцилю ATR при подтверждении: длина хода почти не зависит от ATR, длительность — зависит"); return fig


def fig_event_deciles():
    c = rd("event_cells.parquet"); T_ = [("trend_cont|M1", "dist_atr", "M1: P(тренд +θ/2 раньше −θ/2) − 50"), ("break20|M1", "season_fs", "M1: P(истинный пробой канала 20) − 50"), ("break50|H1", "compress", "H1: P(истинный пробой) − 50, сжатие ATR"),
                                         ("trend_cont|H1", "atr_pct250", "H1: P(продолжение тренда) − 50"), ("trend_cont|D1", "atr_pct250", "D1: P(продолжение тренда) − 50"), ("trend_cont|M10", "atr_z100", "M10: P(продолжение тренда) − 50")]
    fig, ax = plt.subplots(2, 3, figsize=(14, 6.4))
    for a, (t, f, n) in zip(ax.flat, T_):
        for i, (w, (l, col)) in enumerate(WIN.items()):
            z = c[(c.test == t) & (c.feature == f) & (c.win == w)]; a.errorbar(z.decile + 1 + (i - 1) * .18, z.effect * 100, 1.96 * z.se * 100, fmt="o", ms=4, color=col, lw=1.1, label=l)
        a.axhline(0, color=NUL, lw=1); a.set_title(n + ", п.п.", fontsize=9.5); a.set_xlabel(f"дециль {f}")
    ax[0, 0].legend(fontsize=8); sup(fig, "События внутри тренда и флета по децилям ATR-состояния, 95% интервалы с кластерами по дням"); return fig


def fig_flat():
    f = rd("flat_survival.csv"); fig, ax = plt.subplots(1, 4, figsize=(14, 3.5), sharey=True)
    for a, tf in zip(ax, TF4):
        for k, c, n in (("mirror", NUL, "зеркальный рынок"), ("real", B, "рынок")):
            z = f[(f.tf == tf) & (f.kind == k) & (f.n > 100)]; a.plot(z.len, z.p_next5 * 100, color=c, marker="o", ms=4, label=n)
        a.set_xscale("log"); a.set_title(tf); a.set_xlabel("уже длится, баров")
    ax[0].legend(fontsize=8); ax[0].set_ylabel("P(флет продлится ещё 5 баров), %"); sup(fig, "Флет (|ER20| ниже медианы нулевого рынка): на M10–D1 он не «созревает»; на M1 длинные флеты затягиваются"); return fig


def fig_transitions():
    t = rd("transitions.csv"); L = ["флет", "нейтр.", "рост", "падение"]; fig, ax = plt.subplots(2, 4, figsize=(14, 6.2), sharex=True, sharey=True)
    for j, (n, k, q) in enumerate((("все", "real", -1), ("ATR низкий", "real", 0), ("ATR высокий", "real", 2), ("зеркальный рынок", "mirror", -1))):
        for i, tf in enumerate(("M10", "H1")):
            z = t[(t.tf == tf) & (t.kind == k) & (t.tercile == q) & (t.period == 0)].pivot(index="from", columns="to", values="n"); heat(ax[i, j], z.div(z.sum(axis=1), axis=0) * 100, L, L, div=False, vmin=0, vmax=70, fmt="{:.1f}", fs=9); ax[i, j].set_title(f"{tf}: {n}")
    ax[0, 0].set_ylabel("сейчас"); ax[1, 0].set_ylabel("сейчас"); [a.set_xlabel("через 20 баров") for a in ax[1]]; sup(fig, "Матрицы переходов режимов ER20, % (IS): строки почти одинаковы — режим не помнит прошлого, ATR этого не меняет"); return fig


def fig_flat_bounds():
    s = rd("event_surfaces.csv"); s = s[(s.surface == "rev_bounds") & (s.i == 20)]; fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
    for a, tf in zip(ax, TF4):
        for i, (w, (n, c)) in enumerate(WIN.items()):
            z = s[(s.tf == tf) & (s.win == w) & (s.n > 60)]; a.errorbar(z.j + (i - 1) * .06, z.effect, 1.96 * z.se, color=c, marker="o", ms=4, lw=1.4, label=n)
        a.axhline(0, color=NUL, lw=1); a.set_title(tf); a.set_xlabel("граница, ATR от SMA20")
    ax[0].legend(fontsize=8); ax[0].set_ylabel("средний ход к средней, ATR"); sup(fig, "Границы флета в ATR: ожидаемый возврат к средней до издержек, 95% интервалы"); return fig


# ---------------------------------------------------------------- скрытая структура
def fig_hmm():
    s, t = rd("hmm_states.csv"), rd("hmm_transitions.csv"); s = s[(s.tf == "H1") & (s.kind == "atr") & (s.state >= 0) & s.inst.isin(lib.CORE)]; ns = s.state.max() + 1; fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
    z = t[(t.tf == "H1") & (t.kind == "atr") & t.inst.isin(lib.CORE)].groupby(["from", "to"]).p.mean().unstack(); heat(ax[0], z * 100, [f"S{i}" for i in range(ns)], [f"S{i}" for i in range(ns)], div=False, vmin=0, vmax=100, fmt="{:.1f}", fs=10); ax[0].set_title("Переходы за бар, %"); ax[0].set_ylabel("сейчас")
    for a, c, n, k in ((ax[1], "rv_ratio", "Будущая RV / обычная", 1), (ax[2], "er", "Будущий ER20", 1), (ax[3], "p_cont", "P(продолжение), %", 100)):
        for p, (l, col) in enumerate(WIN.values()):
            m = s[s.period == p].groupby("state")[c].agg(["mean", "sem"]) * k; a.errorbar(m.index + (p - 1) * .1, m["mean"], 1.96 * m["sem"], fmt="o", color=col, ms=6, label=l)
        a.set_title(n); a.set_xticks(range(ns), [f"S{i}" for i in range(ns)])
    ax[3].axhline(50, color=NUL, lw=1); ax[1].legend(fontsize=8); sup(fig, "Скрытая марковская модель на ATR-признаках, H1: состояния различают волатильность, но не трендовость"); return fig


def fig_mi():
    m = rd("mutual_info.csv"); m = m[m.inst.isin(lib.CORE) & (m.tf == "H1") & (m.n >= 800)]; fig, ax = plt.subplots(1, 3, figsize=(14, 7.6), sharey=True); hs = sorted(m.h.unique()); fs = m[m.target == "rv"].groupby("feature").mi.mean().sort_values(ascending=False).index[:28]; tg = [t for t in ("rv", "cont", "dir") if t in m.target.unique()]
    for a, t in zip(ax, tg):
        z = m[m.target == t].groupby(["feature", "h"]).mi.mean().unstack().reindex(fs) * 1000; heat(a, z, fs, hs, div=False, vmin=0, vmax=100, fmt="{:.0f}", fs=7.5); a.set_title({"rv": "волатильность", "cont": "продолжение хода", "dir": "направление"}[t]); a.set_xlabel("горизонт")
    sup(fig, "Взаимная информация признаков с будущим, H1, тысячные ната (нелинейные связи; средняя по 6 инструментам)"); return fig


def fig_clusters():
    c = rd("clusters.csv"); fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
    for a, (k, n) in zip(ax, (("volup", "P(рост волатильности), %"), ("trend", "P(тренд дальше), %"), ("flat", "P(флет дальше), %"), ("cont", "P(продолжение), %"))):
        for p, (l, col) in enumerate(WIN.values()):
            z = c[(c.tf == "H1") & (c.period == p)]; a.plot(z.cluster + 1, z[k] * 100, "o", color=col, ms=7, label=l)
        a.set_title(n); a.set_xlabel("кластер (по росту перцентиля ATR)"); lo, hi = a.get_ylim(); a.set_ylim(min(lo, (lo + hi) / 2 - 8), max(hi, (lo + hi) / 2 + 8))
    ax[0].legend(fontsize=8); sup(fig, "Кластеры k-средних в пространстве ATR-признаков, H1: разница — только в волатильности"); return fig


def fig_ml():
    m = rd("ml_ml.csv"); m = m[m.model == "gbm"]; goals = [("volup", "Рост волатильности"), ("trend", "Тренд через 20 баров"), ("flat", "Флет через 20 баров"), ("cont", "Продолжение хода"), ("up", "Рост цены")]; tfs = [t for t in ("M10", "H1", "D1") if t in m.tf.unique()]
    fig, ax = plt.subplots(1, len(tfs), figsize=(14, 5), sharex=True, sharey=True)
    for a, tf in zip(np.atleast_1d(ax), tfs):
        y = 0; yt = []
        for g, n in goals:
            for w, l in (("cv", "CV"), ("oos", "OOS"), ("ctrl", "CTRL")):
                z = m[(m.tf == tf) & (m.goal == g) & (m.win == w)]
                if len(z):
                    z = z.iloc[0]; a.plot([z.auc_base, z.auc_both], [y, y], color=GRID, lw=2, zorder=1)
                    for k, c, q in (("base", NUL, "без ATR"), ("atr", O, "только ATR"), ("both", B, "вместе")):
                        a.errorbar(z[f"auc_{k}"], y, xerr=[[max(z[f"auc_{k}"] - z[f"lo_{k}"], 0)], [max(z[f"hi_{k}"] - z[f"auc_{k}"], 0)]] if k == "both" else None, fmt="o", color=c, ms=6, lw=1.2, label=q if y == 0 else None)
                yt.append((y, f"{n} · {l}" if w == "cv" else l)); y += 1
            y += .6
        a.axvline(.5, color=NUL, lw=1); a.set_yticks([q[0] for q in yt], [q[1] for q in yt]); a.set_title(tf); a.set_xlabel("AUC")
    np.atleast_1d(ax)[0].invert_yaxis(); np.atleast_1d(ax)[0].legend(fontsize=8, loc="lower right"); sup(fig, "Градиентный бустинг: что даёт ATR сверх базовых признаков (purged CV на IS, OOS, CTRL; 95% интервал для полной модели)"); return fig


def fig_shap():
    fig, ax = plt.subplots(1, 2, figsize=(14, 5)); rng = np.random.default_rng(0)
    for a, (k, n) in zip(ax, (("volup", "Рост волатильности"), ("trend", "Тренд через 20 баров"))):
        d = rd(f"shap_points_{k}.parquet"); fs = [c[:-2] for c in d if c.endswith("|s")]; fs = sorted(fs, key=lambda f: d[f + "|s"].abs().mean())
        for i, f in enumerate(fs):
            r = d[f + "|x"].rank(pct=True); s = d[f + "|s"]; im = a.scatter(s, i + rng.normal(0, .12, len(s)), c=r, cmap=SEQ, s=5, lw=0)
        a.set_yticks(range(len(fs)), [f + ("" if f in lib.ATR_FEATURES else " ·база") for f in fs]); a.axvline(0, color=NUL, lw=1); a.set_title(n); a.set_xlabel("SHAP, лог-шансы"); a.set_xlim(-.62, .8)
    cb = fig.colorbar(im, ax=ax, shrink=.7, pad=.01); cb.set_label("значение признака, перцентиль", color=MUT); cb.outline.set_visible(False); sup(fig, "SHAP бустинга, H1: вклад в прогноз волатильности крупный, в прогноз тренда — почти нулевой (одна шкала)"); return fig


# ---------------------------------------------------------------- параметры
def fig_param_ic():
    d = rd("param_ic.parquet"); d = d[(d.stage == 1) & (d.kind == 0) & d.inst.isin(lib.CORE)]; d["w"] = np.where(d.period == 0, 0, 1); fig, ax = plt.subplots(2, 4, figsize=(14, 8))
    for i, tf in enumerate(("H1", "M10")):
        for j, (typ, p) in enumerate((("norm", 0), ("norm", 1), ("fs", 0), ("fs", 1))):
            z = d[(d.tf == tf) & (d.typ == typ) & (d.w == p) & (d.target == "rv")].groupby(["a", "b"]).ic.mean().unstack(); heat(ax[i, j], z, z.index, z.columns, lim=.4, fs=7); ax[i, j].set_title(f"{tf}: " + ("ATR(p) к своей средней" if typ == "norm" else "ATR быстрый / медленный") + (", IS" if p == 0 else ", пост"), fontsize=9.5)
            ax[i, j].set_ylabel("период ATR" if typ == "norm" else "быстрый"); ax[i, j].set_xlabel("окно нормировки" if typ == "norm" else "медленный")
    sup(fig, "Устойчивость параметров: IC с будущей волатильностью. Широкое плато повторяется вне выборки (пост = OOS + CTRL)"); return fig


def fig_thresholds():
    t = rd("thresholds.csv"); t = t[t.inst.isin(lib.CORE)]; fig, ax = plt.subplots(2, 3, figsize=(14, 6), sharex=True)
    for j, tf in enumerate(("M10", "H1", "D1")):
        for i, (c, n) in enumerate((("d_rv", "Δ RV / RV100"), ("d_cont", "Δ ход по тренду, σ√h"))):
            for p, (l, col) in enumerate(WIN.values()):
                z = t[(t.tf == tf) & (t.period == p)].groupby("q")[c].agg(["mean", "sem"]); ax[i, j].plot(z.index, z["mean"], color=col, label=l); ax[i, j].fill_between(z.index, z["mean"] - 1.96 * z["sem"], z["mean"] + 1.96 * z["sem"], color=col, alpha=.13, lw=0)
            ax[i, j].axhline(0, color=NUL, lw=1); ax[i, j].set_title(f"{tf}: {n}")
    [a.set_xlabel("порог перцентиля ATR, %") for a in ax[1]]; ax[0, 0].legend(fontsize=8); sup(fig, "Порог перцентиля 5–95%: разность «выше порога − ниже порога», 95% интервал по инструментам"); return fig


def fig_strat_surf():
    s = rd("strategy_surfaces.csv"); s = s[s.side == "LS"]; fig, ax = plt.subplots(2, 4, figsize=(14, 7.6))
    for i, tf in enumerate(("H4", "H1")):
        for j, (sf, c) in enumerate((("don×k", "sr_is"), ("don×k", "sr_post"), ("atr×k", "sr_is"), ("atr×k", "sr_post"))):
            r = "don" if sf == "don×k" else "atrp"; z = s[(s.tf == tf) & (s.surface == sf)].pivot(index=r, columns="k", values=c); heat(ax[i, j], z, z.index, [f"{k:g}" if k not in (.25, .75, 2.5) else "" for k in z.columns], lim=1.6, fmt="{:.1f}", fs=6.8); ax[i, j].set_title(f"{tf}: " + ("канал × множитель" if r == "don" else "период ATR × множитель") + (", IS" if c == "sr_is" else ", пост"), fontsize=9.5); ax[i, j].set_xlabel("трейлинг k, ATR"); ax[i, j].set_ylabel("канал Дончиана" if r == "don" else "период ATR")
    sup(fig, "Поверхность Шарпа пробоя с ATR-трейлингом (после издержек, портфель 6 инструментов): период ATR почти безразличен; пост = OOS + CTRL"); return fig


# ---------------------------------------------------------------- стратегии
def fig_grid():
    g = rd("grid_portfolio.parquet"); g = g[g.side == "LS"]; fig, ax = plt.subplots(1, 4, figsize=(14, 4.6), sharey=True); K = list(CLS)
    for a, tf in zip(ax, ("M5", "M15", "H1", "H4")):
        for i, c in enumerate(K):
            z = g[(g.tf == tf) & (g.cls == c)]
            for d, col, v in ((-.17, B, z.sr_is), (.17, O, (z.sr_oos + z.sr_ctrl) / 2)):
                q = np.nanquantile(v.clip(-6, 6), [.05, .25, .5, .75, .95]); a.plot(q[[0, 4]], [i + d] * 2, color=col, lw=1); a.plot(q[[1, 3]], [i + d] * 2, color=col, lw=5, solid_capstyle="butt"); a.plot(q[2], i + d, "o", color="white", mec=col, ms=4)
        a.axvline(0, color=NUL, lw=1); a.set_yticks(range(9), [CLS[c] for c in K]); a.set_title(tf); a.set_xlabel("Шарп портфеля"); a.set_xlim(-6.2, 3)
    ax[0].invert_yaxis(); ax[3].plot([], [], color=B, lw=5, label="IS"); ax[3].plot([], [], color=O, lw=5, label="среднее OOS\nи CTRL"); ax[3].legend(loc="center left", fontsize=8); sup(fig, "Вся грубая сетка, Long+Short, после издержек: медиана, квартили и 5–95% по конфигурациям (обрезано на ±6)"); return fig


def fig_classes():
    e = rd("ensembles.csv"); e = e[(e.cost == "base")]; fig, ax = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True); K = list(CLS)
    for a, (sd, n) in zip(ax, (("L", "Только Long"), ("S", "Только Short"), ("LS", "Long + Short"))):
        z = e[(e.side == sd)]; cols = [(tf, w) for tf in ("M15", "H1", "H4") for w in ("is", "post")]; M = np.array([[z[(z.tf == t) & (z.cls == c)][w].iloc[0] for t, w in cols] for c in K]); heat(a, M, [CLS[c] for c in K], [f"{t}\n{'IS' if w == 'is' else 'пост'}" for t, w in cols], lim=2, fs=9); a.set_title(n)
    sup(fig, "Шарп ансамблей (среднее всех конфигураций класса, без отбора) после издержек; «пост» = OOS + CTRL"); return fig


def fig_equity():
    s = rd("ensemble_series.parquet"); s.index = pd.PeriodIndex(s.index, freq="M").to_timestamp(); fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for a, tf in zip(ax, ("H4", "H1", "M15")):
        for c, col in (("sizing", B), ("squeeze", O), ("trend", T), ("exits", Y), ("meanrev", RED)):
            x = s[f"{tf}|{c}|LS"].fillna(0).cumsum() * 100; a.plot(x.index, x, color=col, lw=1.7, label=CLS[c])
        a.axvspan(lib.OOS, s.index[-1], color="#f3f3f3", zorder=0); a.axhline(0, color=NUL, lw=1); a.set_title(tf)
    ax[0].legend(fontsize=8); ax[0].set_ylabel("накопленный результат, % капитала"); sup(fig, "Кривые ансамблей без отбора после издержек (каждый инструмент — 3% месячной волатильности); серое — OOS и CTRL"); return fig


def fig_strat_mirror():
    z = rd("strat_mirror_null.csv"); z = z[z.win.isin(["is", "post"])]; K = list(CLS); fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True, sharex=True)
    for a, tf in zip(ax, ("M15", "H1", "H4")):
        for w, c, d, n in (("is", B, -.12, "IS"), ("post", O, .12, "OOS + CTRL")):
            q = z[(z.tf == tf) & (z.win == w)].set_index("cls").z.reindex(K); a.plot(q, np.arange(9) + d, "o", color=c, ms=7, label=n)
        a.axvspan(-1.96, 1.96, color="#efefef", zorder=0); a.set_yticks(range(9), [CLS[c] for c in K]); a.set_title(tf); a.set_xlabel("z средней валовой сделки против зеркала")
    ax[0].invert_yaxis(); ax[0].legend(loc="lower left", fontsize=8); sup(fig, "До издержек: классы против зеркального рынка. Пробой выигрывает, возврат проигрывает; серая полоса — ±1,96"); return fig


def fig_ablation():
    a_ = rd("ablation.csv"); a_ = a_[a_.tf.isin(["H1", "H4"])]; pick = [("trend", "fs>:1.2", "ATR5/ATR50 > 1,2 → тренд"), ("trend", "fs<:0.8", "ATR5/ATR50 < 0,8 → тренд"), ("trend", "pct>:80", "перцентиль > 80 → тренд"), ("trend", "pct<:20", "перцентиль < 20 → тренд"), ("trend", "er>:0.25", "ER > 0,25 → тренд"), ("trend", "adx>:25", "ADX > 25 → тренд"), ("trend", "hurst>:0.5", "Hurst > 0,5 → тренд"), ("trend", "vwap", "сторона VWAP → тренд"),
                                                                         ("squeeze", "5", "сжатие < 5% → пробой"), ("squeeze", "20", "сжатие < 20% → пробой"), ("volbreak", "pct>:50", "перцентиль > 50 → импульс"), ("meanrev", "fs<:1.0", "ATR5/ATR50 < 1 → возврат"), ("meanrev", "pct<:20", "перцентиль < 20 → возврат"), ("exits", "atr", "выход по ATR вместо постоянного"), ("sizing", "atr14", "размер ~1/ATR вместо постоянного"), ("sizing", "rv20", "размер ~1/RV вместо постоянного")]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True, sharex=True)
    for x, tf in zip(ax, ("H1", "H4")):
        for i, (c, v, n) in enumerate(pick):
            z = a_[(a_.tf == tf) & (a_.cls == c) & (a_.value.astype(str) == v)]
            for col, w, d, l in ((B, "is", -.13, "IS"), (O, "post", .13, "OOS + CTRL")):
                if len(z):
                    x.plot(z[f"t_{w}"].iloc[0], i + d, "o", color=col, ms=6, label=l if i == 0 else None)
        x.axvspan(-1.96, 1.96, color="#efefef", zorder=0); x.axvline(0, color=NUL, lw=1); x.set_yticks(range(len(pick)), [p[2] for p in pick]); x.set_title(tf); x.set_xlabel("t прироста средней сделки в парах «с фильтром − без»")
    ax[0].invert_yaxis(); ax[0].legend(loc="lower right", fontsize=8); sup(fig, "Добавленная ценность ATR и соперников: прирост валовой сделки при прочих равных; серая полоса — ±1,96"); return fig


def fig_years():
    y, b = rd("ensembles_by_year.csv"), rd("ensembles_by_instrument.csv"); K = [(t, c) for t in ("H4", "H1") for c in ("trend", "squeeze", "exits", "sizing")]; fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), width_ratios=(1.15, 1))
    M = y.pivot_table(index=["tf", "cls"], columns="year", values="ret_pct").loc[K]; L = [f"{t} · {CLS[c]}" for t, c in K]; heat(ax[0], M, L, M.columns, lim=9, fmt="{:+.1f}", fs=8.5); ax[0].set_title("Результат по годам, % капитала")
    z = b[b.side == "LS"]; M = np.array([[z[(z.tf == t) & (z.cls == c) & (z.inst == i)].sr_post.iloc[0] for i in lib.INST] for t, c in K]); heat(ax[1], M, [""] * 8, lib.INST, lim=2, fmt="{:+.1f}", fs=9); ax[1].set_title("Шарп OOS + CTRL по инструментам"); sup(fig, "Устойчивость трендовых ансамблей во времени и по инструментам"); return fig


def fig_adaptive():
    m, s, c = rd("adaptive_metrics.csv"), rd("adaptive_series.parquet"), rd("adaptive_calibration.csv"); s.index = pd.PeriodIndex(s.index, freq="M").to_timestamp(); fig, ax = plt.subplots(1, 4, figsize=(14, 3.9))
    z = m[(m.tf == "H1") & (m.set == "both") & ~m.year.isin(["all", "transfer"])]
    for g, n, col in (("volup", "рост волатильности", B), ("trend", "тренд", O), ("flat", "флет", T)):
        q = z[z.goal == g]; ax[0].plot(q.year.astype(int), q.auc, color=col, marker="o", ms=4, label=n); k = c[(c.tf == "H1") & (c.goal == g)]; ax[1].plot(k.pred, k.obs, color=col, marker="o", ms=4)
    ax[0].axhline(.5, color=NUL, lw=1); ax[0].set_title("H1: AUC вне выборки по годам"); ax[0].legend(fontsize=8); ax[1].plot([.1, .75], [.1, .75], color=NUL, ls="--", lw=1); ax[1].set_title("H1: калибровка"); ax[1].set_xlabel("прогноз"); ax[1].set_ylabel("частота")
    for a, tf in zip(ax[2:], ("H1", "H4")):
        for md, n, col in (("always", "всегда тренд", NUL), ("atr", "ATR-перцентиль > 50", O), ("model", "по P(тренд)", B), ("both", "+ возврат при P(флет)", RED)):
            x = s[f"{tf}|{md}"].dropna().cumsum() * 100; a.plot(x.index, x, color=col, lw=1.7, label=n)
        a.set_title(f"{tf}: переключение, % капитала"); a.axhline(0, color=GRID, lw=1); a.xaxis.set_major_locator(mpl.dates.YearLocator(2)); a.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
    ax[2].legend(fontsize=8); sup(fig, "Адаптивная модель режимов (ежегодное переобучение на прошлом): волатильность прогнозируется, режим тренда — нет"); return fig


def fig_validation():
    M = json.loads((R / "strategy_meta.json").read_text()); w = rd("walk_forward_cpcv.csv"); s = rd("strategies_selected.csv"); s = s[s.side == "LS"]; fig, ax = plt.subplots(1, 3, figsize=(14, 4.4)); K = list(CLS)
    P_ = np.array([[M[t]["pbo"][c] for t in ("M5", "M15", "H1", "H4")] for c in K]); heat(ax[0], P_, [CLS[c] for c in K], ("M5", "M15", "H1", "H4"), div=False, vmin=0, vmax=1, fs=9); ax[0].set_title("PBO внутри класса")
    for tf, col in (("H1", B), ("H4", O), ("M15", T)):
        z = s[s.tf == tf]; ax[1].plot(z.sr_is, (z.sr_oos + z.sr_ctrl) / 2, "o", color=col, ms=7, label=tf); q = w[(w.tf == tf) & (w.cls != "all")]; ax[2].plot(q.sr_wf_pre, q.sr_wf_post, "o", color=col, ms=7, label=tf)
    for a in ax[1:]:
        lo, hi = -3, 3; a.plot([lo, hi], [lo, hi], color=NUL, ls="--", lw=1); a.axhline(0, color=NUL, lw=.8); a.axvline(0, color=NUL, lw=.8); a.set_xlim(-1.6, 2.4); a.set_ylim(-3, 2.6)
    ax[1].legend(); ax[1].set_title("Отобранные на IS модели"); ax[1].set_xlabel("Шарп IS"); ax[1].set_ylabel("средний Шарп OOS и CTRL"); ax[2].set_title("Walk-forward"); ax[2].set_xlabel("Шарп до 2025"); ax[2].set_ylabel("Шарп 2025–2026"); sup(fig, "Переобучение: вероятность PBO и усадка результата вне выборки (точка — класс)"); return fig


# ---------------------------------------------------------------- дополнения (extra.py)
def fig_value():
    v = rd("value.csv"); fig, ax = plt.subplots(2, 4, figsize=(14, 6.2), sharex=True, sharey="row"); x = np.arange(1, 11)
    for j, tf in enumerate(TF4):
        for i, c in enumerate("ms"):
            for k, p, col, l in (("рынок", 0, B, "IS"), ("рынок", 1, O, "2025–2026"), ("зеркало", 0, NUL, "зеркало")):
                z = v[(v.tf == tf) & (v.h == 20) & (v.kind == k) & (v.period == p)].set_index("d")[c]; ax[i, j].plot(x, z * (100 if c == "m" else 1), color=col, marker="o", ms=4, lw=1.3 if k == "зеркало" else 2, label=l)
            ax[i, j].axhline(0, color=INK, lw=.7)
        ax[0, j].set_title(f"{tf}, через 20 баров"); ax[1, j].set_xlabel("дециль перцентиля ATR")
    ax[0, 0].set_ylabel("размер хода к среднему, %"); ax[1, 0].set_ylabel("ход со знаком, ATR·√h"); ax[0, 0].legend(); sup(fig, "Что происходит после каждого уровня ATR. Сверху — насколько далеко, снизу — в какую сторону"); return fig


def fig_contrib():
    s = rd("contrib_series.parquet"); x = pd.PeriodIndex(s.index, freq="M").to_timestamp(); fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
    for a, tf in zip(ax, ("H1", "H4")):
        for k, c in (("пробой 50 без ATR", NUL), ("+ трейлинг 5 ATR", B), ("+ трейлинг и размер", Y), ("+ трейлинг и сжатие", T), ("возврат от 3 ATR", O)):
            a.plot(x, s[f"{tf}|{k}"].cumsum() * 100, color=c, label=k)
        a.axvspan(lib.OOS, x[-1], color="#f3f3f3", zorder=0); a.axhline(0, color=MUT, lw=.7); a.set_title(tf); a.set_ylabel("накопленный результат, % капитала")
    ax[0].legend(loc="lower left"); sup(fig, "Один и тот же пробой без ATR и с ATR, после издержек. Серый фон — вне выборки"); return fig


def fig_3d():
    s = rd("strategy_surfaces.csv"); s = s[s.side == "LS"]; fig = plt.figure(figsize=(14, 4.6))
    for i, (tf, sf, r, n) in enumerate((("H4", "don×k", "don", "канал"), ("H1", "don×k", "don", "канал"), ("H4", "atr×k", "atrp", "период ATR"), ("H1", "atr×k", "atrp", "период ATR"))):
        z = s[(s.tf == tf) & (s.surface == sf)].pivot(index=r, columns="k", values="sr_is"); a = fig.add_subplot(1, 4, i + 1, projection="3d"); u, w = np.meshgrid(np.arange(z.shape[1]), np.arange(z.shape[0]))
        a.plot_surface(u, w, z.to_numpy(), cmap=DIV, vmin=-1.6, vmax=1.6, lw=0); a.set_xticks(range(0, z.shape[1], 3), [f"{q:g}" for q in z.columns[::3]]); a.set_yticks(range(0, z.shape[0], 2), z.index[::2]); a.set(title=f"{tf}: {n} × трейлинг", xlabel="трейлинг, ATR", ylabel=n, zlim=(-1.6, 1.6)); a.view_init(26, -125)
    sup(fig, "Поверхность Шарпа IS: важен множитель трейлинга, а период ATR почти не важен"); return fig
