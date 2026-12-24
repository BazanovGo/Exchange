"""Интерактивный дашборд RSI: один HTML без внешних зависимостей, данные из results/ упакованы в int8 (hex)."""
import causal  # noqa: F401
import json

import numpy as np
import pandas as pd

import plots
import surf
from osc import RES as R

import dashboard as AD  # noqa: E402  (../atr/dashboard.py: plotly_js, hexed)

NS = [n for n in range(2, 31)] + [35, 40, 45, 50, 60, 70, 80, 100, 120, 150, 200, 250]; LI = np.arange(0, 50, 2); PN = np.arange(2, 251, 5)


def name(s):
    """Механика словами: какое событие какую позицию открывает."""
    if not s.startswith("("):
        return s
    k, n, U, L = eval(s, {"__builtins__": {}}); m, a = surf.KEEP[k] if isinstance(k, str) else surf.MECH[k]; ev = (f"U{U}↑", f"U{U}↓", f"L{L}↑", f"L{L}↓")
    return f"RSI({n}): " + ", ".join(f"{ev[e]} {('Short', 'Flat', 'Long')[x + 1]}" for e, x in zip(m, a))


def data():
    tf = [t for t in plots.TF4 if (R / f"maps_{t}.npz").exists()]; M = {}; i = np.array(NS) - 2
    for t in tf:
        z = np.load(R / f"maps_{t}.npz")
        for k, w in (("sr_is", "i"), ("sr_post", "p")):
            M[t + w] = AD.hexed(z[k][:, i][:, :, LI][:, :, :, LI])
    p = np.load(R / "pairs.npz"); P = {k: AD.hexed(p[k][::5, ::5]) for k in p.files}; c = np.load(R / "cross_maps.npz"); C, CN = {}, {}
    for t in ("M1", "M10", "H1", "D1"):
        n = c[f"{t}_n"]; s = np.arange(0, len(n), max(1, len(n) // 60)); a = c[f"{t}_t"][s][..., [0, 3, 4, 5, 6]]; C[t] = AD.hexed(a); CN[t] = n[s].tolist()
    ca = pd.read_csv(R / "candidates.csv"); ca = ca[["tf", "group", "system", "gross_is", "sr_is", "sr_oos", "sr_ctrl", "stress_post", "corr_ctl", "alpha_t_is", "alpha_t_post", "sides"]]
    ca["system"] = ca.system.map(name)
    return dict(TF=tf, NS=NS, LV=[int(x) for x in plots.LV[LI]], MN=plots.MN, M=M, P=P, PN=PN.tolist(), PT=sorted({k.split("_")[1] for k in p.files}), PK={"two": "быстрый и медленный RSI", "sma": "RSI и его SMA", "ema": "RSI и его EMA", "vel": "RSI и он же j баров назад", "asym": "AG(i) и AL(j)"}, C=C, CN=CN,
                CA=ca.astype(object).where(ca.notna(), None).to_dict("records"), CAT=pd.read_csv(R / "catalog.csv").fillna("").to_dict("records"), REJ=pd.read_csv(R / "catalog_rejected.csv").fillna("").to_dict("records"))


if __name__ == "__main__":
    j = json.dumps(data(), ensure_ascii=False, separators=(",", ":"), default=lambda o: o.item()).replace("</", "<\\/").replace("NaN", "null"); h = (R.parent / "dash_template.html").read_text(); out = R / "dashboard.html"
    out.write_text(h.replace("/*PLOTLY*/", AD.plotly_js()).replace("/*DATA*/null", j)); print(out, round(out.stat().st_size / 1e6, 2), "МБ")
