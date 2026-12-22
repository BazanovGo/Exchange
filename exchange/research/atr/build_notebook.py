"""Сборка notebooks/04_atr_research.ipynb из notebook_src.md. Числа в тексте — выражения {{…}}, вычисляемые по results/."""
import json
import re
import sys

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient

import lib

R = lib.RES; OUT = lib.HERE.parents[1] / "notebooks" / "04_atr_research.ipynb"
ic = pd.read_parquet(R / "ic.parquet").set_index(["tf", "feature", "target", "h"]); ca = pd.read_csv(R / "causal_tests.csv"); cx = ca.set_index(["tf", "feature", "target", "h"]); ev = pd.read_csv(R / "event_tests.csv")
en = pd.read_csv(R / "ensembles.csv"); ab = pd.read_csv(R / "ablation.csv").astype({"value": str}); ml = pd.read_csv(R / "ml_ml.csv"); vf = pd.read_csv(R / "vol_forecast.csv"); to = pd.read_parquet(R / "touch.parquet")
mf = pd.read_csv(R / "trend_flat_vs_mirror.csv"); mf = mf[mf.inst == "CORE"].set_index(["tf", "metric"]); rq = pd.read_csv(R / "return_quantiles.csv"); cu = pd.read_csv(R / "cusum_events.csv"); ba = pd.read_csv(R / "bayes_cells.csv"); mm = pd.read_csv(R / "m10_momentum.csv")
WN = ("is", "oos", "ctrl"); num = lambda x, d=2, s="": f"{x:{s}.{d}f}".replace("-", "−").replace(".", ","); tri = lambda v, d=2, s="+": " / ".join(num(x, d, s) for x in v)
dr = ca[(ca.target == "dir") & (ca.group == "ATR")]; br = ev[ev.kind.isin(["break20", "break50", "break100"]) & ev.tf.isin(["M10", "H1", "D1"])]; dv = ev[~ev.volatility_only]; core = lambda d: d[d.inst.isin(lib.CORE)]


def _abl(tf, c, v):
    r = ab[(ab.tf == tf) & (ab.cls == c) & (ab.value == v)].iloc[0]; return tri((r.t_is, r.t_post), 1)


def _auc(tf, g, k="auc_both", w=("cv", "oos", "ctrl")):
    m = ml[(ml.model == "gbm") & (ml.tf == tf) & (ml.goal == g)].set_index("win")[k]; return tri([m[x] for x in w], 2, "")


def _ens(tf, c):
    r = en[(en.tf == tf) & (en.cls == c) & (en.side == "LS") & (en.cost == "base")].iloc[0]; return f"{num(r['all'])} [{num(r.lo)}; {num(r.hi)}]"


def _touch(d):
    z = core(to[(to.tf == "H1") & (to.feature == "atr_pct250") & (to.decile == d) & np.isclose(to.k, 3)]); m = (z.p_with + z.p_against).groupby(z.period).mean() * 50; return tri(m, 0, "")


NS = dict(icv=lambda *k: tri([ic.loc[k][f"ic_{w}"] for w in WN]), cav=lambda *k: tri([cx.loc[k][f"b_{w}"] for w in WN], 3), r2=lambda h, m: tri([core(vf[(vf.h == h) & (vf.model == m) & (vf.win == w)]).r2.mean() for w in WN], 3, ""),
          dm=lambda h: num(core(vf[(vf.h == h) & (vf.model == "DM HAR+ATR против HAR")]).r2.mean(), 1), nd=int(dr.confirmed.sum()), nd_all=len(dr), nb=int(br.confirmed.sum()), nb_all=len(br), nev=int(dv.confirmed.sum()), nev_all=len(dv), abl=_abl, auc=_auc,
          auct=lambda tf, g: _auc(tf, g, w=("transfer",)), ens=_ens, touch=_touch, tail=lambda w, s: num(core(rq[(rq.tf == "M10") & (rq.h == 10) & (rq.win == w) & (rq.state == s)]).p_abs3.mean() * 100, 1),
          mir=lambda *k: num(mf.loc[k].real) + "θ", mir0=lambda *k: num(mf.loc[k].null) + "θ", mirp=lambda *k: num(mf.loc[k].real * 100, 0), mirp0=lambda *k: num(mf.loc[k].null * 100, 0), cus=lambda s: num(cu[cu.side == s].rv_ratio.mean()), nbay=len(ba),
          bay=lambda tf: num(ba[ba.tf == tf].post.mean(), 3), dsr=num(pd.read_csv(R / "strategies_selected.csv").dsr_neff.max()), evv=lambda t, f: tri([ev[(ev.test == t) & (ev.feature == f)].iloc[0][f"b_{w}"] * 100 for w in WN], 1),
          m10=tri([core(mm[(mm.feature == "atr_z100") & (mm.q == .8) & (mm.h == 10) & (mm.win == w)]).gross_bp.mean() for w in WN], 1))

cells = []
for kind, body in re.findall(r"^%% (md|code)\n(.*?)(?=^%% |\Z)", (lib.HERE / "notebook_src.md").read_text(), re.S | re.M):
    if kind == "md":
        cells.append(nbformat.v4.new_markdown_cell(re.sub(r"\{\{(.+?)\}\}", lambda m: str(eval(m[1], NS)), body.strip())))
    else:
        cells.append(nbformat.v4.new_code_cell(body.strip()))
nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(OUT.parent)}}).execute()
for c in nb.cells:                                  # дата выполнения ячеек меняет файл без смысла
    c.metadata.pop("execution", None)
OUT.write_text(nbformat.writes(nb)); print(OUT, round(OUT.stat().st_size / 1e6, 2), "МБ, ячеек", len(nb.cells), "МБ;", "ошибок", sum(o.get("output_type") == "error" for c in nb.cells for o in c.get("outputs", [])))
if "--text" in sys.argv:
    print("\n\n".join(c.source for c in nb.cells if c.cell_type == "markdown"))
