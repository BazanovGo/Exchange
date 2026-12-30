"""Сборка notebooks/06_ma_trend_research.ipynb из notebook_src.md. Числа в тексте — выражения {{…}}, вычисляемые по results/."""
import base64
import io
import re

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient
from PIL import Image

from ma_core import HERE, RES, TFS, sharpe

OUT = HERE.parents[1] / "notebooks" / "06_ma_trend_research.ipynb"; rd = lambda f: pd.read_csv(RES / f)
CB, ZN = "H1 + H4 + D1", "набор EMA + зона"


def num(x, d=2):
    return f"{x:.{d}f}".replace("-", "−").replace(".", ",")


sys_ = rd("systems.csv").set_index(["tf", "system"]); pm = rd("systems_mirror_p.csv").set_index(["tf", "system"]); fl = pd.concat(rd(f"filters_{k}.csv") for k in ("M5", "M15", "D1_H4_H1")).set_index(["key", "tf"]); va = rd("validation.csv").set_index("tf"); mr = rd("mirrors.csv").set_index(["tf", "stat", "agg"]); tr = rd("trades.csv").set_index(["tf", "system", "win"]); ty = rd("types.csv").set_index(["tf", "type"])
lg = rd("legs_count.csv"); lg = lg[lg.bin == 5].groupby(["tf", "seed"])["size"].sum().unstack("tf"); cp = rd("legs_capture.csv.gz").query("kind == 'рынок' and sys == 'ema'").groupby(["tf", "bin"])[["cap", "size"]].sum(); hz = rd("horizon.csv"); ser = pd.read_parquet(RES / "systems_series.parquet"); yr = pd.Series(100 * ser[f"{CB}|{ZN}"].to_numpy().reshape(12, 12).sum(1), range(2015, 2027)); ins = rd("systems_inst.csv").set_index(["tf", "system", "inst"])
over = lambda f, tfs=TFS: " / ".join(f(t) for t in tfs)
NS = dict(num=num, sm=lambda t, s, k, d=2: num(sys_.loc[(t, s), k], d), so=lambda s, k, tfs=TFS, d=2: over(lambda t: num(sys_.loc[(t, s), k], d), tfs), pv=lambda k: num(pm.loc[(CB, ZN), k], 3), fo=lambda k, a, tfs=TFS, d=1: over(lambda t: num(fl.loc[(k, t), a], d), tfs), vo=lambda k, tfs=TFS, d=2: over(lambda t: num(va.loc[t, k], d), tfs), mo=lambda k, a="p", tfs=TFS, d=3: over(lambda t: num(mr.loc[(t, k, "среднее по видам"), a], d), tfs),
          to=lambda k, w="is", s=ZN, tfs=("H1", "H4", "D1"), d=0: over(lambda t: num(tr.loc[(t, s, w), k], d), tfs), ti=lambda t, k, a: num(ty.loc[(t, k), a]), big=lambda: over(lambda t: f"{lg.loc[-1, t]:.0f}", ("H1", "H4", "D1")), bigm=lambda: over(lambda t: num(lg.drop(-1)[t].iloc[:20 if t == "H1" else 40].fillna(0).mean(), 0), ("H1", "H4", "D1")), cp=lambda b: over(lambda t: num(abs(100 * cp.cap[t, b] / cp["size"][t, b]), 0), ("H1", "H4", "D1")), yr=yr, ins=lambda t, w="post": num(ins.loc[(CB, ZN, t), f"sr_{w}"]), CB=CB, ZN=ZN, np=np,
          rat=lambda t: num(sys_.loc[(t, "набор EMA"), "sides"] / sys_.loc[(t, ZN), "sides"], 1), bt=lambda t: f"{va.type[t]} {va.F[t]}/{va.S[t]}")
fs = pd.read_parquet(RES / "filters_D1_H4_H1.parquet"); xs = ser[f"{CB}|{ZN}"].to_numpy()
NS |= dict(pos=lambda t: num(100 * va.pos_is[t], 0), n22=float(sharpe(np.r_[xs[:84], xs[108:]])), bw=lambda sl: " / ".join(num(float(sharpe(sum(fs[f"{t}|band{k}"] for t in ("H1", "H4", "D1")).to_numpy()[sl]))) for k in ("0.25", "0.5", "1")))


def pack(png):
    """256 цветов на график. Если в base64 случайно сложились буквы, похожие на ключ (AKIA…), — другое число цветов."""
    im = Image.open(io.BytesIO(base64.b64decode(png))).convert("RGB")
    for k in range(256, 200, -1):
        f = io.BytesIO(); im.quantize(k, dither=Image.Dither.NONE).save(f, "PNG", optimize=True); t = base64.b64encode(f.getvalue()).decode()
        if "AKIA" not in t:
            return t
    raise ValueError("не удалось закодировать график")


cells = []
for kind, body in re.findall(r"^%% (md|code)\n(.*?)(?=^%% |\Z)", (HERE / "notebook_src.md").read_text(), re.S | re.M):
    cells.append(nbformat.v4.new_markdown_cell(re.sub(r"\{\{(.+?)\}\}", lambda m: str(eval(m[1], NS)), body.strip())) if kind == "md" else nbformat.v4.new_code_cell(body.strip()))
nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(OUT.parent)}}).execute()
for i, c in enumerate(nb.cells):
    c.metadata.pop("execution", None); c["id"] = f"c{i}"
    for o in c.get("outputs", []):
        if "image/png" in o.get("data", {}):
            o["data"]["image/png"] = pack(o["data"]["image/png"])
OUT.write_text(nbformat.writes(nb)); print(OUT.name, round(OUT.stat().st_size / 1e6, 2), "МБ, ячеек", len(nb.cells), "графиков", sum("image/png" in o.get("data", {}) for c in nb.cells for o in c.get("outputs", [])))
