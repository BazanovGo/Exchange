"""Раздел 8: Monte Carlo, 100 000 путей на каждую пару «объект × метод», все 15 моделей на одних и тех же путях."""
import sys
import time

from numba import set_num_threads
from vince_models import *

METHODS = ["shuffle", "bootstrap", "block", "stationary", "parametric", "regime", "extreme"]
LV = np.array([5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90]) / 100
PCT = [1, 5, 10, 25, 50, 75, 90, 95, 99]
KILL, HALF = .2, .5


@njit(parallel=True, cache=True)
def paths(X, add, sizes, sgn, H, N, method, block, seed, mu, sd, ztab, state, P, lists, lens, pe, shock):
    n, M = X.shape; nh = len(H); T = H[-1]
    term = np.full((nh, M, N), np.nan, np.float32); mdd = term.copy(); low = term.copy(); uw = term.copy(); streak = np.full((nh, N), np.nan, np.float32)
    for p in prange(N):
        np.random.seed(seed + p); e = np.ones(M); top = np.ones(M); d = np.zeros(M); lo = np.ones(M); u = np.zeros(M); um = np.zeros(M); run = 0; rm = 0; hi = 0
        perm = np.random.permutation(n) if method == 0 else np.zeros(1, np.int64); i = np.random.randint(0, n); s = state[i]
        for t in range(T):
            hit = False; z = 0.0
            if method == 0:
                if t >= n:
                    break
                i = perm[t]
            elif method == 1:
                i = np.random.randint(0, n)
            elif method == 2:
                i = np.random.randint(0, n) if t % block == 0 else (i + 1) % n
            elif method == 3 or method == 6:
                i = np.random.randint(0, n) if t == 0 or np.random.random() < 1 / block else (i + 1) % n
                hit = method == 6 and np.random.random() < pe
            elif method == 4:
                v = np.random.random() * (len(ztab) - 1); k = int(v); z = ztab[k] + (v - k) * (ztab[min(k + 1, len(ztab) - 1)] - ztab[k])
            else:
                v = np.random.random(); k = 0
                while k < P.shape[1] - 1 and v > P[s, k]:
                    k += 1
                s = k; i = lists[s, np.random.randint(0, lens[s])]
            bad = (mu[min(4, M - 1)] + sd[min(4, M - 1)] * z <= 0) if method == 4 else (hit or sgn[i] < 0); flat = method != 4 and not hit and sgn[i] == 0
            if bad:
                run += 1; rm = max(rm, run)
            elif not flat:
                run = 0
            for m in range(M):
                r = mu[m] + sd[m] * z if method == 4 else -shock * sizes[m] if hit else X[i, m]
                if e[m] <= 0:
                    e[m] = 0.0
                elif add[m]:
                    e[m] = max(e[m] + r, 0.0)
                else:
                    e[m] *= max(1 + r, 0.0)
                if e[m] >= top[m]:
                    top[m] = e[m]; u[m] = 0
                else:
                    u[m] += 1; um[m] = max(um[m], u[m]); d[m] = max(d[m], 1 - e[m] / top[m]); lo[m] = min(lo[m], e[m])
            if t + 1 == H[hi]:
                for m in range(M):
                    term[hi, m, p] = e[m]; mdd[hi, m, p] = d[m]; low[hi, m, p] = lo[m]; uw[hi, m, p] = um[m]
                streak[hi, p] = rm; hi += 1
                if hi == nh:
                    break
    return term, mdd, low, uw, streak


def wilson(k, n, z=1.96):
    p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * ((p * (1 - p) + z * z / 4 / n) / n) ** .5 / (1 + z * z / n); return max(c - h, 0), min(c + h, 1)


def states(index, F):
    """Режим волатильности дня: тройки по 60-дневному среднему модулю потока рынка, порог только по прошлому."""
    b = pd.concat([pd.read_pickle(WORK / f"bars_{a}_D1.pkl").s_close.tz_localize(None).pct_change().abs().rename(a) for a in CORE], axis=1); b = b / b.expanding(60).mean().shift(); v = weekday(b.mean(axis=1).fillna(0)).rolling(20, min_periods=5).mean().shift(); lo, hi = v.expanding(60).quantile(1 / 3).shift(), v.expanding(60).quantile(2 / 3).shift()
    s = (v > lo).astype(int) + (v > hi).astype(int); return s.reindex(index, method="ffill").fillna(1).astype(np.int64).to_numpy()


def setup(X, sizes, st, xr, block, per_event):
    """Общие входы ядра: матрица доходностей, t-распределение, цепь режимов."""
    from scipy import stats
    nz = xr[xr != 0]; nu = float(np.clip(stats.t.fit((xr - xr.mean()) / xr.std(), floc=0)[0], 2.5, 60)); z = stats.t.ppf(np.linspace(.00005, .99995, 20001), nu); z = z / np.sqrt(np.mean(z ** 2)); K = 3; P = np.full((K, K), 1e-9)
    np.add.at(P, (st[:-1], st[1:]), 1); P = np.cumsum(P / P.sum(1, keepdims=True), 1); L = [np.flatnonzero(st == k) for k in range(K)]; L = [l if len(l) else np.arange(len(st)) for l in L]; w = max(map(len, L)); lists = np.zeros((K, w), np.int64)
    for k, l in enumerate(L):
        lists[k, :len(l)] = l
    return dict(X=X, add=ADD, sizes=sizes, sgn=np.sign(xr), mu=X.mean(0), sd=X.std(0), ztab=z, state=st, P=P, lists=lists, lens=np.array([len(l) for l in L]), pe=1 / per_event, shock=3 * -xr.min(), block=block), nu


def collect(o, method, kind, H, names, out, days_per_unit, Q, PR):
    term, mdd, low, uw, sk = out; N = term.shape[2]
    for h, hz in enumerate(H):
        if np.isnan(term[h, 0, 0]):
            continue
        for q, v in zip(PCT, np.percentile(sk[h], PCT)):
            Q.append((o, method, "любая", kind, names[h], "loss_streak", f"P{q}", v))
        for m, nm in enumerate(MODELS):
            a, b, c, u = term[h, m], mdd[h, m], low[h, m], uw[h, m]
            for lab, v in (("terminal", a), ("maxdd", b), ("underwater", u)):
                Q += [(o, method, nm, kind, names[h], lab, f"P{q}", x) for q, x in zip(PCT, np.percentile(v, PCT))] + [(o, method, nm, kind, names[h], lab, "mean", float(v.mean(dtype=np.float64)))]
            lg = np.log(np.maximum(a, 1e-12)); Q.append((o, method, nm, kind, names[h], "log_growth", "mean", float(lg.mean(dtype=np.float64))))
            ev = {f"DD≥{int(l * 100)}%": b >= l for l in LV} | {"убыток": a < 1, "удвоение": a >= 2, "потеря половины": c <= HALF, "прекращение торговли": c <= KILL}
            for k, v in ev.items():
                x = int(v.sum()); l, r = wilson(x, N); PR.append((o, method, nm, kind, names[h], k, x, N, x / N, l, r))


def main(objs=OBJ, N=None):
    set_num_threads(4); N = N or CFG["monte_carlo"]["paths"]; T, F = load(); D = streams(T, F); TS = trade_streams(T); C = CFG["monte_carlo"]; Q, PR, META = [], [], []
    for o in objs:
        S = D[o]; fit = window(S.index, "IS"); X, sizes = returns(S, fit); x = S.R.to_numpy(); st = states(S.index, F); w = 1 / len(SYS) if o == "PORT" else 1.0
        t = TS[o]; R = t.R.to_numpy() * w; sv = pd.Series(scale_vol(x, VOL / 252 ** .5), S.index).reindex(t.entry.dt.normalize(), method="ffill").bfill().to_numpy(); Y = np.column_stack([Q0 * t.ct * w, Q0 * t.pc * w, Q0 * R, sv * R] + [k * R for k in sizes[4:]]); stt = pd.Series(st, S.index).reindex(t.entry.dt.normalize(), method="ffill").bfill().astype(np.int64).to_numpy(); per = len(t) / (len(x) / 252)
        for kind, a, H, names in (("дни", setup(X, sizes, st, x, C["block_days"], 504), np.array([252 * y for y in C["year_horizons"]]), [f"{y} г." for y in C["year_horizons"]]), ("сделки", setup(Y, sizes, stt, R, C["block_trades"], 2 * per), np.array(C["trade_horizons"]), [f"{y} сд." for y in C["trade_horizons"]])):
            k, nu = a; META.append(dict(object=o, unit=kind, n=len(k["X"]), student_nu=nu, trades_per_year=per, shock_R=k["shock"], event_prob=k["pe"]))
            for j, me in enumerate(METHODS):
                t0 = time.time(); out = paths(k["X"], k["add"], k["sizes"], k["sgn"], H, N, j, k["block"], SEED + 1000003 * j, k["mu"], k["sd"], k["ztab"], k["state"], k["P"], k["lists"], k["lens"], k["pe"], k["shock"]); collect(o, me, kind, H, names, out, 1, Q, PR); print(o, kind, me, round(time.time() - t0, 1), flush=True)
    c = ["object", "method", "model", "unit", "horizon"]; return pd.DataFrame(Q, columns=c + ["metric", "stat", "value"]), pd.DataFrame(PR, columns=c + ["event", "hits", "paths", "p", "lo", "hi"]), pd.DataFrame(META)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else None; o = sys.argv[2].split(",") if len(sys.argv) > 2 else OBJ
    q, p, m = main(o, n)
    if n is None:
        q.to_parquet(RAW / "mc_quantiles.parquet", index=False); p.to_parquet(RAW / "mc_probabilities.parquet", index=False); m.to_csv(TAB / "10_mc_setup.csv", index=False)
        b = pd.concat([q.assign(kind="квантиль"), p.rename(columns=dict(event="metric", p="value")).assign(kind="вероятность", stat="p")]); b.to_parquet(RUN / "09_Monte_Carlo.parquet", index=False)
        p.to_csv(TAB / "10_mc_probabilities.csv", index=False, float_format="%.6g")
    v = p[(p.unit == "дни") & (p.horizon == "1 г.") & p.object.isin(["PORT"]) & p.model.isin(["ATR Sizing", "0.10 Optimal F", "1.00 Optimal F"]) & p.event.isin(["DD≥15%", "DD≥25%", "DD≥40%", "убыток", "потеря половины"])]
    print(v.pivot_table(index=["model", "event"], columns="method", values="p").round(4).to_string()); print(m.round(3).to_string())
