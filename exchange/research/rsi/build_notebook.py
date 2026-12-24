"""Сборка notebooks/05_rsi_research.ipynb из notebook_src.md. Числа в тексте — выражения {{…}}, вычисляемые по results/."""
import re
import sys

import nbformat
import pandas as pd
from nbclient import NotebookClient

import causal  # noqa: F401  (каталог rsi раньше atr)
from osc import RES as R

HERE = R.parent; OUT = HERE.parents[1] / "notebooks" / "05_rsi_research.ipynb"; TF = ("M5", "M15", "H1", "H4")
ca = pd.read_csv(R / "candidates.csv").set_index(["tf", "system"]); vl = pd.read_csv(R / "validation.csv").set_index("tf"); ge = pd.read_csv(R / "geometry.csv"); cs = pd.read_csv(R / "cross_summary.csv")


def num(x, d=2):
    return f"{x:.{d}f}".replace("-", "−").replace(".", ",")


pr = pd.read_csv(R / "pairs.csv")
dv = pd.read_csv(R / "divergence_summary.csv").query("kind == 'рынок'"); ex = pd.read_csv(R / "exits_summary.csv").set_index(["tf", "entry", "group"])
nl = pd.read_csv(R / "null_max.csv").query("mech == '8 механик' and geometry == 'U > L'").set_index("tf")
ml = pd.read_csv(R / "ml_sets.csv").set_index(["tf", "goal", "set", "win"]).auc
NS = dict(au=lambda t, g, s: num((ml[t, g, s, "oos"] + ml[t, g, s, "ctrl"]) / 2, 3), sx=lambda t, s, k: num(ca.loc[(t, s), k], 0 if k == "sides" else 2), nu=lambda t, k: num(nl.loc[t, k]), dc=int(dv.confirmed.sum()), dn=f"{int(dv.tests.sum()):,}".replace(",", " "), xp=lambda t, e: num(100 * ex.loc[(t, e, "sltp")].pos_is, 0), pp=lambda k, t: num(100 * pr[(pr.kind == k) & (pr.tf == t) & pr.mirror.isna() & (pr.dir == "следование")].pos_post.iloc[0], 0), sy=lambda s, k: " / ".join(num(ca.loc[(t, s), k]) for t in TF), va=lambda k: " / ".join(num(vl.loc[t, k]) for t in TF), gc=lambda t: num(ge[(ge.tf == t) & (ge.geometry == "U > L")]["corr"].mean()),
          ed=num(pd.read_csv(R / "pca.csv").eff_dim.mean(), 0), zf=int(cs[cs.kind == "зеркало"].confirmed.sum()), rb=num(pd.read_csv(R / "scale.csv").query("tf == 'M1'").round_bp.mean(), 1))
vr = pd.read_csv(R / "variants.csv"); vm = vr[vr.spec == "rma"].set_index(["tf", "mech"])


def vb(t):
    q = vr[(vr.spec != "rma") & (vr.tf == t)]; m = vm.loc[t].loc[q.mech]; return num(100 * ((q.plateau_is.to_numpy() > m.plateau_is.to_numpy()) & (q.plateau_post.to_numpy() > m.plateau_post.to_numpy())).mean(), 0)


def nt():
    return "| Таймфрейм | Рынок | Зеркала, среднее | Зеркала, максимум | Число зеркал | p |\n|---|---|---|---|---|---|\n" + "\n".join(f"| {t} | {num(q.plateau)} | {num(q.mirror_mean)} | {num(q.mirror_max)} | {int(q.mirrors)} | {num(q.p, 3)} |" for t, q in ((t, nl.loc[t]) for t in TF))


NS |= dict(vb=vb, nt=nt, xc=lambda t, e: num(100 * ex.loc[(t, e, "cd")].pos_is, 0))
cells = []
for kind, body in re.findall(r"^%% (md|code)\n(.*?)(?=^%% |\Z)", (HERE / "notebook_src.md").read_text(), re.S | re.M):
    if kind == "md":
        cells.append(nbformat.v4.new_markdown_cell(re.sub(r"\{\{(.+?)\}\}", lambda m: str(eval(m[1], NS)), body.strip())))
    else:
        cells.append(nbformat.v4.new_code_cell(body.strip()))
nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(OUT.parent)}}).execute()
for i, c in enumerate(nb.cells):                    # дата выполнения и случайные id меняют файл без смысла
    c.metadata.pop("execution", None); c["id"] = f"c{i}"
OUT.write_text(nbformat.writes(nb)); print(OUT, round(OUT.stat().st_size / 1e6, 2), "МБ, ячеек", len(nb.cells), "картинок", sum("image/png" in o.get("data", {}) for c in nb.cells for o in c.get("outputs", [])))
if "--text" in sys.argv:
    print("\n\n".join(c.source for c in nb.cells if c.cell_type == "markdown"))
