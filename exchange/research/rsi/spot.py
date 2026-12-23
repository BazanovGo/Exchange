"""Единственное экономически заметное пятно карты пересечений — RSI(35–43)↑60–61 на H1 — как сделка с удержанием.
Сравнение с тем, что даёт любой вход по силе тренда: пробой канала и цена выше EMA(2n−1) на ту же величину."""
import causal
import numpy as np
import pandas as pd

import surf
from osc import RES, lib, rsi


def trades(b, sig, hold, w, tick):
    """Непересекающиеся сделки Long: вход O[t+1], выход O[t+1+hold]. → (индекс, чистый ход, валовой ход)."""
    lo = np.log(b.o); out = []; free = 0; rc = np.cumsum(b.roll)
    for t in np.flatnonzero(sig):
        if t >= free and t + 1 + hold < b.n:
            g = lo[t + 1 + hold] - lo[t + 1]; c = (2 + 2 * (rc[t + 1 + hold] - rc[t + 1])) * (1e-4 + tick[t]); out.append((t, (g - c) * 1e4, g * 1e4)); free = t + 1 + hold
    return np.array(out).reshape(-1, 3)


def main():
    rows = []; up = lambda x, k: (x > k) & (lib.lag(x, 1) <= k)
    for tf in ("H1", "H4", "M15"):
        for nm, f in {**{f"RSI({n})↑{k}": (lambda b, n=n, k=k: up(rsi(b, n), k)) for n in (14, 28, 35, 40, 43, 56) for k in (55, 60, 65, 70)}, **{f"RSI({n})↓{k} Short": (lambda b, n=n, k=k: up(100 - rsi(b, n), 100 - k)) for n in (35, 40, 43) for k in (40,)},
                      **{f"пробой канала {n}": (lambda b, n=n: up(np.sign(b.c - lib.lag(lib.r_extreme(b.h, n, 1.0)[0], 1)), 0)) for n in (20, 50, 100)}}.items():
            for hold in (5, 10):
                D = []
                for t in lib.CORE:
                    b = lib.load(t, tf); z = trades(b, f(b), hold, 0, lib.TICK[t] / b.raw); s = -1 if "Short" in nm else 1; i = z[:, 0].astype(int)
                    if s < 0:
                        z[:, 1] = z[:, 1] - 2 * z[:, 2]
                        z[:, 2] *= -1
                    D.append(pd.DataFrame(dict(inst=t, year=np.asarray(b.t.year)[i], mo=np.asarray(b.t.year * 12 + b.t.month)[i], net=z[:, 1] * surf_w[t], gross=z[:, 2] * surf_w[t])))
                d = pd.concat(D); r = dict(tf=tf, rule=nm, hold=hold)
                for w, q in (("is", d.year < 2025), ("oos", d.year == 2025), ("ctrl", d.year == 2026)):
                    y = d[q]; m = y.groupby("mo").net.sum(); r.update({f"n_{w}": len(y), f"net_{w}": y.net.mean(), f"gross_{w}": y.gross.mean(), f"t_{w}": m.mean() / m.std() * np.sqrt(len(m))})
                r["inst_pos"] = int((d[d.year < 2025].groupby("inst").net.mean() > 0).sum()); rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(RES / "spot.csv", index=False, float_format="%.4g"); print(d[d.hold == 10].round(2).to_string())


if __name__ == "__main__":
    s = {t: surf.sigma(t) for t in lib.CORE}; m = np.mean(list(s.values())); surf_w = {t: m / s[t] for t in lib.CORE}; main()
