"""Интерактивный дашборд: один HTML без внешних зависимостей. Данные — из results/, упакованы в int16 (hex)."""
import hashlib
import io
import json
import tarfile
import urllib.request

import numpy as np
import pandas as pd

import lib
import strat
from figures import CLS

R = lib.RES
FE = ["atr_pct250", "natr", "atr_z100", "fs_5_50", "fs_14_100", "roc5", "slope_t20", "compress", "expand", "sq_dur", "dist_atr", "dir_eff", "season_fs", "volvol", "climax", "rv20", "er20", "adx14"]
ME = {"p_up": ("P(рост), %", 100), "p_cont": ("P(продолжение хода 20 баров), %", 100), "z": ("Средний ход, ATR·√h", 1), "zcont": ("Средний ход по тренду, ATR·√h", 1), "rv_bp": ("Реализованная волатильность, б.п.", 1),
      "mfe": ("MFE, ATR", 1), "mae": ("MAE, ATR", 1), "p_trend": ("P(режим «тренд» по ER), %", 100), "p_flat": ("P(режим «флет» по ER), %", 100), "kurt": ("Эксцесс хода", 1)}
TF, HO, IN = ["M1", "M10", "H1", "D1"], list(lib.HORIZONS), ["CORE"] + list(lib.INST)


PLOTLY = ("https://registry.npmjs.org/plotly.js-cartesian-dist-min/-/plotly.js-cartesian-dist-min-2.35.2.tgz",
          "395b45bfc8b83b3141946e3c60ea293e1087023be5fd69773111af559adb2aac")


def plotly_js():
    """Сборка plotly.js только с декартовыми графиками: в 3,4 раза меньше полной и без адресов картографических сервисов."""
    f = lib.WORK / "plotly-cartesian-2.35.2.tgz"
    if not f.exists():
        f.write_bytes(urllib.request.urlopen(PLOTLY[0], timeout=60).read())
    b = f.read_bytes()
    if hashlib.sha256(b).hexdigest() != PLOTLY[1]:
        raise SystemExit(f"{f}: контрольная сумма не совпала")
    return tarfile.open(fileobj=io.BytesIO(b)).extractfile("package/plotly-cartesian.min.js").read().decode()


def hexed(a):
    """Hex строками по 76 знаков: сплошная строка в миллионы символов парализует поиск секретов в run_checks.py."""
    s = a.tobytes().hex(); return "\n".join(s[i:i + 76] for i in range(0, len(s), 76))


def pack(a, s):
    a = np.asarray(a, float) * s; q = np.where(np.isfinite(a), np.clip(np.round(a), -32767, 32767), -32768).astype("<i2"); return hexed(q)


def data():
    s = pd.read_parquet(R / "states.parquet"); s = s[s.feature.isin(FE) & (s.decile >= 0)]; D = {}; SC = {"rv_bp": 10, "kurt": 100}
    shp = (len(IN), len(TF), len(FE), 3, 10, len(HO)); ix = [s.inst.map({k: i for i, k in enumerate(IN)}), s.tf.map({k: i for i, k in enumerate(TF)}), s.feature.map({k: i for i, k in enumerate(FE)}), s.period, s.decile, s.h.map({k: i for i, k in enumerate(HO)})]; ix = tuple(np.asarray(i, int) for i in ix)
    import warnings
    warnings.simplefilter("ignore")
    for m, (_, k) in ME.items():
        A = np.full(shp, np.nan); A[ix] = s[m]; A[0] = np.nanmean(A[1:7], 0); sc = SC.get(m, 10000 if k == 100 else 1000); D[m] = {"b": pack(A, sc), "s": k / sc}
    N = np.full(shp[:5], 0); q = s[s.h == 1]; j = tuple(np.asarray(i, int) for i in (q.inst.map({k: i for i, k in enumerate(IN)}), q.tf.map({k: i for i, k in enumerate(TF)}), q.feature.map({k: i for i, k in enumerate(FE)}), q.period, q.decile)); N[j] = q.n; N[0] = N[1:7].sum(0)
    t = pd.read_parquet(R / "touch.parquet"); K = sorted(t.k.unique()); t = t[t.feature == "atr_pct250"]; T = {}
    for (i, f, p), z in t.assign(any=(t.p_with + t.p_against) / 2 * 100, win=t.p_with_first / (t.p_with_first + t.p_against_first) * 100).pipe(lambda d: pd.concat([d, d[d.inst.isin(lib.CORE)].groupby(["tf", "period", "decile", "k"])[["any", "win", "med_bars"]].mean().reset_index().assign(inst="CORE")])).groupby(["inst", "tf", "period"]):
        T[f"{i}|{f}|{p}"] = {m: z.pivot(index="k", columns="decile", values=m).reindex(index=K, columns=range(10)).round(1).astype(object).where(lambda d: d.notna(), None).values.tolist() for m in ("any", "win", "med_bars")}
    c = pd.read_csv(R / "causal_tests.csv"); w = pd.read_parquet(R / "ic.parquet"); w = w[w.target.isin(["rv", "mfe"])].rename(columns={"ic_is": "b_is", "ic_oos": "b_oos", "ic_ctrl": "b_ctrl"}); P = pd.concat([c, w]); F = list(lib.ATR_FEATURES) + list(lib.BASE_FEATURES); PR = {}
    for (f, y), z in P.groupby(["tf", "target"]):
        g = lambda v: z.pivot(index="feature", columns="h", values=v).reindex(index=F, columns=HO); PR[f"{f}|{y}"] = {**{k: g(f"b_{k}").astype(float).round(4).astype(object).where(lambda d: d.notna(), None).values.tolist() for k in ("is", "oos", "ctrl")}, "ok": (g("confirmed") == True).astype(int).values.tolist()}  # noqa: E712
    e = pd.read_csv(R / "ensembles.csv"); e = e.rename(columns={"is": "is_"}); EN = {f"{r.tf}|{r.cls}|{r.side}|{r.cost}": [round(float(x), 2) for x in (r.is_, r.oos, r.ctrl, r.all, r.lo, r.hi, r.ann_ret, r.maxdd, r.sr_wo_best6, r.transfer)] for r in e.itertuples(index=False)}
    ser = pd.read_parquet(R / "ensemble_series.parquet"); SE = {k: (ser[k].fillna(0).cumsum() * 100).round(2).tolist() for k in ser}
    g = pd.read_parquet(R / "grid_portfolio.parquet"); GR = {}
    for (f, k, sd), z in g.groupby(["tf", "cls", "side"]):
        z = z.sort_values("cfg"); GR[f"{f}|{k}|{sd}"] = [z.sr_is.round(2).tolist(), ((z.sr_oos + z.sr_ctrl) / 2).round(2).tolist()]
    PG = {k: [", ".join(f"{a}={'∞' if b == strat.INF else b}" for a, b in p.items()) for p in strat.grid(k)] for k in strat.GRID}
    u = pd.read_csv(R / "strategy_surfaces.csv"); SU = {}
    for (f, k, sd), z in u.groupby(["tf", "surface", "side"]):
        r = "don" if k == "don×k" else "atrp"; a, b = (z.pivot(index=r, columns="k", values=v).round(2) for v in ("sr_is", "sr_post")); SU[f"{f}|{k}|{sd}"] = [a.index.tolist(), a.columns.tolist(), a.values.tolist(), b.values.tolist()]
    x = pd.read_csv(R / "transitions.csv"); TR = {f"{f}|{k}|{q}|{p}": z.pivot(index="from", columns="to", values="n").values.tolist() for (f, k, q, p), z in x.groupby(["tf", "kind", "tercile", "period"])}
    return dict(IN=IN, TF=TF, FE=FE, HO=HO, K=[float(k) for k in K], ME={k: v[0] for k, v in ME.items()}, D=D, N=hexed(N.astype("<i4")), T=T, F=F, NA={**lib.ATR_FEATURES, **lib.BASE_FEATURES}, PR=PR, CLS=CLS, EN=EN, SE=SE, MO=list(ser.index), GR=GR, PG=PG, SU=SU, TR=TR,
                CAT=pd.read_csv(R / "catalog.csv").fillna("").to_dict("records"), REJ=pd.read_csv(R / "catalog_rejected.csv").fillna("").to_dict("records"))


def main():
    h = (lib.HERE / "dashboard_template.html").read_text(); j = json.dumps(data(), ensure_ascii=False, separators=(",", ":"), default=lambda o: o.item()).replace("</", "<\\/").replace("NaN", "null")
    out = lib.RES / "dashboard.html"; out.write_text(h.replace("/*PLOTLY*/", plotly_js()).replace("/*DATA*/null", j)); print(out, round(out.stat().st_size / 1e6, 2), "МБ")


if __name__ == "__main__":
    main()
