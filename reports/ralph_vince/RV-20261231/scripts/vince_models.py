"""15 моделей размера позиции. Масштабы берутся только с периода до 2025 года."""
from vince_core import *
from vince_math import *

FR = [.05, .10, .15, .20, .25, .33, .50, .75, 1.0]
MODELS = ["Fixed Contracts", "Fixed Fractional", "Fixed Risk", "Vol Targeting", "ATR Sizing"] + [f"{k:.2f} Optimal F" for k in FR] + ["Kelly 0.25"]
ADD = np.array([m in ("Fixed Contracts", "Fixed Risk") for m in MODELS])     # без реинвестирования
OBJ = SYS + ["PORT"]
Q0, VOL = .01, .15


def load():
    T = pd.read_pickle(WORK / "trades.pkl"); F = pd.read_pickle(WORK / "flows.pkl"); return T[T.asset.isin(CORE)].reset_index(drop=True), F


def streams(T, F):
    """Для каждого объекта: дневные потоки в R, в доле цены и в контрактах, нормированные к среднему риску IS."""
    P = []
    for s in SYS:
        for a in CORE:
            p = F[s, a].attrs["parts"].copy(); d = T[(T.system == s) & (T.asset == a)].set_index("n"); p["system"], p["asset"] = s, a
            isr = d[d.entry < OOS]; p["rp"] = p.n.map(d.risk_pct); p["rk"] = p.n.map(d.risk); p["pc"] = p.R * p.rp / isr.risk_pct.mean(); p["ct"] = p.R * p.rk / isr.risk.mean(); P.append(p)
    P = pd.concat(P); idx = weekday(P.groupby("day").R.sum()).index; o = {}
    for s in SYS:
        o[s] = pd.DataFrame({k: weekday(P[P.system == s].groupby("day")[k].sum()).reindex(idx, fill_value=0) for k in ("R", "pc", "ct")})
    o["PORT"] = sum(o[s] for s in SYS) / len(SYS)
    return o


def trade_streams(T):
    o = {}
    for s in OBJ:
        d = (T[T.system == s] if s != "PORT" else T).sort_values(["exit", "entry"]).reset_index(drop=True); m = {a: g[g.entry < OOS] for a, g in d.groupby("asset")}
        rp, rk = d.asset.map({a: g.risk_pct.mean() for a, g in m.items()}), d.asset.map({a: g.risk.mean() for a, g in m.items()})
        o[s] = pd.DataFrame(dict(R=d.R, pc=d.R * d.risk_pct / rp, ct=d.R * d.risk / rk, entry=d.entry, exit=d.exit)); 
    return o


def q_opt(x):
    """Доля капитала на 1 R при полном f: f*/|худший результат|."""
    return opt_f(x) / -x.min() if x.mean() > 0 else 0.0


def scale_vol(x, target, n=60):
    sd = pd.Series(x).rolling(n, min_periods=20).std().shift().fillna(pd.Series(x).expanding(5).std().shift()).bfill().to_numpy()
    return np.minimum(target / np.maximum(sd, 1e-9), 4 * target / np.median(sd))


def returns(S, fit, per_year=252.0):
    """Матрица доходностей (наблюдения × модели) и доли капитала на 1 R."""
    x = S.R.to_numpy(); q = q_opt(x[fit]); kelly = .25 * max(x[fit].mean() / (x[fit] ** 2).mean(), 0); sv = scale_vol(x, VOL / per_year ** .5)
    c = [Q0 * S.ct, Q0 * S.pc, Q0 * x, sv * x, Q0 * x] + [k * q * x for k in FR] + [kelly * x]
    return np.column_stack([np.asarray(v, float) for v in c]), np.array([Q0, Q0, Q0, np.median(sv[fit]), Q0] + [k * q for k in FR] + [kelly])


def equity(r, add):
    return 1 + np.cumsum(r) if add else np.cumprod(np.maximum(1 + r, 0))


def perf(r, add):
    e = np.r_[1, equity(r, add)]; e = np.where(np.minimum.accumulate(e) <= 0, 0, e); D = dd(np.maximum(e, 0)); y = len(r) / 252
    return dict(cagr=max(e[-1], 0) ** (1 / y) - 1, twr=e[-1], maxdd=D.max(), sharpe=sharpe(r), ulcer=(D ** 2).mean() ** .5, worst_day=r.min(), log_growth=np.log(e[-1]) / y if e[-1] > 0 else -np.inf)
