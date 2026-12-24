"""Графики для страниц RSI и ATR в AlfaNadzor: python publish_charts.py <каталог>."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import causal  # noqa: F401
import plots as F
from osc import lib, rsi


def hero():
    """Главный итог: классика против обратной логики до и после издержек."""
    d = F.rd("candidates.csv").set_index(["tf", "system"]); fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True); p = np.arange(4)
    for a, (k, t) in zip(ax, (("gross_is", "До издержек, 2015–2024"), ("sr_is", "После издержек, 2015–2024"))):
        for s, c, l, o in (("con", F.O, "Классика: ниже 30 — купить, выше 70 — продать", -.2), ("mom", F.B, "Наоборот: выше 70 — купить, ниже 30 — продать", .2)):
            v = [d.loc[(f, f"('{s}', 14, 70, 30)"), k] for f in F.TF4]; a.bar(p + o, v, .36, color=c, label=l)
            for x, y in zip(p + o, v):
                a.text(x, y + (.05 if y >= 0 else -.05), f"{y:.2f}".replace(".", ",").replace("-", "−"), ha="center", va="bottom" if y >= 0 else "top", fontsize=10)
        a.axhline(0, color=F.INK, lw=.8); a.set_xticks(p, F.TF4); a.set_title(t); a.grid(axis="x", visible=False); a.set_ylim(-2.7, 2.1)
    ax[0].set_ylabel("коэффициент Шарпа"); ax[0].legend(loc="upper left"); F.sup(fig, "RSI(14) с линиями 70 и 30: портфель шести фьючерсов"); return fig


def identity():
    """RSI пересекает 50 ровно тогда, когда цена пересекает EMA(27)."""
    b = lib.load("BR", "H1"); x = rsi(b, 14); e = lib.smooth(b.c, 27, 2); i = np.flatnonzero(np.asarray(b.t >= pd.Timestamp("2024-09-02")))[:260]; q = np.arange(len(i)); up = b.c[i] > e[i]; assert ((x[i] > 50) == up).all()
    fig, ax = plt.subplots(2, 1, figsize=(13, 5.6), sharex=True, height_ratios=(1.5, 1)); ax[0].plot(q, b.raw[i], color=F.INK, lw=1.3, label="цена Brent, H1"); ax[0].plot(q, e[i] * b.raw[i] / b.c[i], color=F.O, lw=2, label="средняя EMA(27)"); ax[1].plot(q, x[i], color=F.B, lw=1.6, label="RSI(14)"); ax[1].axhline(50, color=F.O, lw=1.6)
    for a in ax:
        a.fill_between(q, 0, 1, where=up, transform=a.get_xaxis_transform(), color=F.B, alpha=.08, lw=0, step="mid"); a.legend(loc="upper right"); a.grid(axis="x", visible=False)
    k = np.arange(0, len(i), 52); ax[1].set_xticks(k, [b.t[i[j]].strftime("%d.%m.%Y") for j in k]); ax[1].set_ylabel("RSI"); ax[0].set_ylabel("долларов"); F.sup(fig, "Голубой фон: RSI выше 50. В те же часы цена выше EMA(27)"); return fig


def winrate():
    """Доля прибыльных сделок и средний результат сделки."""
    d = F.rd("metrics.csv"); d = d[(d.win == "IS") & d.system.isin(["контртренд 70/30, n = 14", "следование 70/30, n = 14"]) & (d.tf != "M5")]; fig, ax = plt.subplots(1, 2, figsize=(13, 3.9)); T = ["M15", "H1", "H4"]; p = np.arange(3)
    for a, (k, t) in zip(ax, (("win_rate", "Доля прибыльных сделок, %"), ("exp_bp", "Средний результат сделки после издержек, б.п."))):
        for s, c, o, l in (("контртренд 70/30, n = 14", F.O, -.2, "классика 70/30"), ("следование 70/30, n = 14", F.B, .2, "наоборот")):
            v = d[d.system == s].set_index("tf")[k].reindex(T); a.bar(p + o, v, .36, color=c, label=l)
            for x, y in zip(p + o, v):
                a.text(x, y, f"{y:.0f}".replace("-", "−"), ha="center", va="bottom" if y >= 0 else "top", fontsize=10)
        a.axhline(0, color=F.INK, lw=.8); a.set_xticks(p, T); a.set_title(t); a.grid(axis="x", visible=False); a.margins(y=.2)
    ax[0].legend(loc="upper left", ncol=2); ax[0].set_ylim(0, 85); F.sup(fig, "Классика чаще выигрывает, но теряет деньги"); return fig


def atr_hero():
    """Уровень ATR (децили 2015–2024) против размера и стороны следующего хода; среднее периода вычтено из стороны."""
    A={0:[],1:[]}; S={0:[],1:[]}; h=20
    for t in lib.CORE:
        b=lib.load(t,"H1"); a=lib.atr(b)/b.c; lo=np.log(b.o); y=np.full(b.n,np.nan); y[:-h-1]=lo[h+1:]-lo[1:-h]; per=np.asarray(b.t>=lib.OOS).astype(int); ok=np.isfinite(a)&np.isfinite(y)&(np.arange(b.n)>60); q=np.nanquantile(a[ok&(per==0)],np.arange(.1,1,.1)); d=np.searchsorted(q,a)
        m=np.abs(y[ok&(per==0)]).mean()
        for p in (0,1):
            k=ok&(per==p); A[p].append([np.abs(y[k&(d==i)]).mean()/m if (k&(d==i)).sum()>50 else np.nan for i in range(10)]); S[p].append([(y[k&(d==i)].mean()-y[k].mean())/m if (k&(d==i)).sum()>50 else np.nan for i in range(10)])
    fig,ax=plt.subplots(1,2,figsize=(13,4.3),sharey=True); x=np.arange(10)
    for a,D,t in ((ax[0],A,"Размер хода за 20 часов"),(ax[1],S,"Сторона: средний ход вверх или вниз")):
        for p,c,o,l in ((0,F.B,-.2,"2015–2024"),(1,F.O,.2,"2025–2026")): a.bar(x+o,np.nanmean(D[p],0),.36,color=c,label=l)
        a.axhline(0,color=F.INK,lw=.8); a.set_title(t); a.set_xticks(x,range(1,11)); a.set_xlabel("уровень ATR: 1 — самый спокойный рынок, 10 — самый бурный"); a.grid(axis="x",visible=False)
    ax[0].set_ylabel("в долях среднего хода"); ax[0].legend(loc="upper left"); F.sup(fig,"ATR знает, насколько далеко пойдёт цена, но не знает куда (H1, шесть фьючерсов)")
    return fig


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for nm, f in (("01_hero", hero), ("02_identity", identity), ("03_equity", F.fig_candidates), ("04_winrate", winrate), ("05_maps_h1", lambda: F.fig_maps("H1")), ("06_null", F.fig_null), ("07_value", F.fig_value), ("08_exits_h1", lambda: F.fig_exits("H1")), ("09_divergence", F.fig_div), ("10_variants", F.fig_variants), ("11_ml", F.fig_ml), ("atr_hero", atr_hero)):
        g = f(); g.savefig(out / f"{nm}.png", dpi=130, bbox_inches="tight"); plt.close(g); print(nm, round((out / f"{nm}.png").stat().st_size / 1024), "КБ")


if __name__ == "__main__":
    main(sys.argv[1])
