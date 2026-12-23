"""Экономика подтверждённых пересечений и карта значений RSI: ход в базисных пунктах против издержек круга."""
import causal
import numpy as np
import pandas as pd

import maps
from osc import RES, WORK, lib


def scale():
    r = []
    for tf in ("M1", "M10", "H1", "D1"):
        for t in lib.CORE:
            b = lib.load(t, tf); m = np.asarray(b.t < lib.OOS); a = np.nanmedian((lib.atr(b) / b.c)[m]) * 1e4; r.append(dict(tf=tf, inst=t, atr_bp=a, round_bp=2 * (1 + 1e4 * lib.TICK[t] / np.median(b.raw[m]))))
    return pd.DataFrame(r)


def main():
    s = scale(); s.to_csv(RES / "scale.csv", index=False, float_format="%.4g"); g = s.groupby("tf")[["atr_bp", "round_bp"]].mean(); print(g.round(1).to_string()); c = pd.read_parquet(RES / "cross_confirmed.parquet"); c["bp_is"] = c.m_is * np.sqrt(c.h) * c.tf.map(g.atr_bp)
    c["bp_worst"] = np.sign(c.m_is) * np.minimum(np.abs(c.m_oos), np.abs(c.m_ctrl)) * np.sqrt(c.h) * c.tf.map(g.atr_bp); c["round_bp"] = c.tf.map(g.round_bp); c["pays"] = c.bp_worst.abs().clip(upper=c.bp_is.abs()) > c.round_bp
    c["type"] = np.where((c.side == "вверх") == (c.m_is > 0), "продолжение", "разворот"); c.to_parquet(RES / "cross_confirmed.parquet"); c["zone"] = pd.cut(c.level, [0, 20, 40, 60, 80, 99], labels=["1–20", "21–40", "41–60", "61–80", "81–99"])
    t = c.groupby(["tf", "side", "zone", "type"], observed=True).agg(cells=("n", "size"), n_med=("n", "median"), h_med=("h", "median"), bp_is=("bp_is", "median"), bp_worst=("bp_worst", "median"), pays=("pays", "sum"), round_bp=("round_bp", "first")).reset_index(); t.to_csv(RES / "cross_economics.csv", index=False, float_format="%.4g"); print(t.round(1).to_string())
    print(c[c.pays].sort_values("bp_worst", key=abs, ascending=False).groupby(["tf", "side"]).head(8)[["tf", "n", "level", "side", "h", "m_is", "m_oos", "m_ctrl", "t_is", "count", "bp_is", "bp_worst", "round_bp"]].round(3).to_string())
    rows = []
    for tf in ("M1", "M10", "H1", "D1"):
        for sfx, k in (("", "рынок"), ("_m0", "зеркало")):
            V = np.load(WORK / f"value_{tf}{sfx}.npy").astype(float).sum(0); V = np.stack([V[:, 0], V[:, 1:].sum(1)], 1)
            for i, n in enumerate(maps.VP):
                base = V[i].sum(1)
                for w in (0, 1):
                    for h in (1, 5, 10, 20, 50, 100, 250):
                        a = V[i, w, :, h - 1]; u = base[w, h - 1]
                        for lo in range(0, 100, 5):
                            z = a[lo:lo + 5].sum(0); m = max(z[0], 1); rows.append((tf, k, n, ("is", "post")[w], h, lo, z[0], z[1] / m, z[2] / m - u[2] / u[0], np.sqrt(z[3] / m), z[4] / m, z[5] / m))
    pd.DataFrame(rows, columns="tf kind n win h rsi count p_up z rms mfe mae".split()).to_parquet(RES / "value_map.parquet")


if __name__ == "__main__":
    main()
