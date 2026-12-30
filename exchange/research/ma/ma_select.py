"""Разбор полного перебора: карты, виды средних, период в днях, выбор по плато IS, SPA, PBO, DSR, walk-forward, зеркала."""
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps

from ma_core import ACT, HERE, RES, TFS, TYPES, WIN, WORK, lib, periods, portfolio, sharpe
from ma_grid import KEYS, pairs, plateau

sys.path.insert(2, str(HERE.parent / "ma_crossover_5m"))
from robust import deflated_sharpe, effective_trials, pbo_cscv, reality_check_spa  # noqa: E402


def load(tf):
    Z = {t: np.load(WORK / f"g_{t}_{tf}.npz") for t in lib.INST}; return {t: (z["G"], z["C"], z["K"]) for t, z in Z.items()}


def days(tf):
    """Баров в торговом дне, среднее по портфелю."""
    return np.mean([len(lib.load(t, tf).c) / len(lib.load(t, "D1").c) for t in lib.CORE])


def main(tf):
    X = load(tf); P = np.array(periods(tf)); m = len(P); ij = pairs(m); bd = days(tf); rng = np.random.default_rng(0)
    side = {n: {t: (v[0][:, :, i], v[1][:, :, i]) if i is not None else (v[0].sum(2), v[1].sum(2)) for t, v in X.items()} for n, i in (("LS", None), ("L", 0), ("S", 1))}
    g, c = (portfolio({t: v[i] for t, v in side["LS"].items()}) for i in (0, 1)); N = {"base": g - c, "zero": g, "stress": g - 2 * c}; net = N["base"]     # (вид, пара, месяц)
    S = {(k, w): sharpe(v[..., WIN[w]]) for k, v in N.items() for w in ("is", "post")}
    np.savez_compressed(RES / f"maps_{tf}.npz", P=P, ij=ij, **{f"{k}_{w}": v.astype(np.float16) for (k, w), v in S.items()})
    yr = {w: np.mean([X[t][2][..., i] / max(ACT[t][sl].sum() / 12, 1e-9) for t in lib.CORE], 0) for w, i, sl in (("is", 0, slice(0, 120)), ("post", 1, slice(120, 144)))}
    pl = np.stack([plateau(s, ij, m) for s in S["base", "is"]]); ty = []
    for a, k in enumerate(TYPES):
        b = int(pl[a].argmax()); i, j = ij[b]; r = dict(tf=tf, type=k, F=P[i], S=P[j], days_S=P[j] / bd, plateau_is=pl[a, b], sr_is=S["base", "is"][a, b], sr_post=S["base", "post"][a, b], sides=yr["is"][a, b])
        for w in ("is", "post"):
            r |= {f"mean_{w}": S["base", w][a].mean(), f"gross_{w}": S["zero", w][a].mean(), f"stress_{w}": S["stress", w][a].mean(), f"pos_{w}": (S["base", w][a] > 0).mean()}
        r["rho"] = sps.spearmanr(S["base", "is"][a], S["base", "post"][a])[0]; r["price_mean_is"], r["price_mean_post"] = (S["base", w][a][ij[:, 0] == 0].mean() for w in ("is", "post")); ty.append(r)
    pd.DataFrame(ty).to_csv(RES / f"types_{tf}.csv", index=False, float_format="%.4g")
    # период медленной линии в днях: среднее по видам и быстрым линиям
    h = []
    for j in range(1, m):
        q = ij[:, 1] == j; h.append(dict(tf=tf, S=P[j], days=P[j] / bd, sides=yr["is"][:, q].mean(), **{f"{k}_{w}": S[k, w][:, q].mean() for k in ("base", "zero") for w in ("is", "post")}))
    pd.DataFrame(h).to_csv(RES / f"horizon_{tf}.csv", index=False, float_format="%.4g")
    sd = []
    for n, v in side.items():
        gn = portfolio({t: q[0] - q[1] for t, q in v.items()})
        sd.append(dict(tf=tf, side=n, **{f"{q}_{w}": f(sharpe(gn[..., WIN[w]])) for w in ("is", "post") for q, f in (("mean", np.mean), ("pos", lambda x: (x > 0).mean()))}))
    pd.DataFrame(sd).to_csv(RES / f"sides_{tf}.csv", index=False, float_format="%.4g")
    # --- отбор
    a, b = np.unravel_index(pl.argmax(), pl.shape); x = net[a, b]; big = net.reshape(-1, 144); lab = np.repeat(np.arange(len(TYPES)), len(ij)); is_ = slice(0, 120); big = np.nan_to_num(big); ok = (big[:, is_] != 0).sum(1) >= 60; big, lab, pf = big[ok], lab[ok], pl.ravel()[ok]
    R = dict(tf=tf, n_models=len(big), type=TYPES[a], F=P[ij[b, 0]], S=P[ij[b, 1]], plateau=pl[a, b], sr_is=sharpe(x[is_]), sr_oos=sharpe(x[WIN["oos"]]), sr_ctrl=sharpe(x[WIN["ctrl"]]), sr_post=sharpe(x[WIN["post"]]), mean_is=S["base", "is"].mean(), mean_post=S["base", "post"].mean(), pos_is=(S["base", "is"] > 0).mean(), pos_post=(S["base", "post"] > 0).mean(), rho=sps.spearmanr(S["base", "is"].ravel(), S["base", "post"].ravel())[0])
    top = np.argsort(-pf)[:len(pf) // 10]; R["top10_post"] = sharpe(big[top][:, WIN["post"]]).mean()
    R["spa_is"] = reality_check_spa(big, months=is_, B=1000, seed=1)["spa_p"]; R["spa_all"] = reality_check_spa(big, months=slice(0, 144), B=1000, seed=1)["spa_p"]
    R["pbo"] = pbo_cscv(big, n_blocks=12, n_splits=400, months=is_)["pbo"]; R["n_eff"] = effective_trials(big, is_, 2000); v = np.var(sharpe(big[:, is_]) / 12 ** .5)
    R["dsr_is"] = deflated_sharpe(x[is_], len(big), v)["dsr"]; R["dsr_all"] = deflated_sharpe(x, len(big), v)["dsr"]; R["dsr_neff"] = deflated_sharpe(x, R["n_eff"], v)["dsr"]
    o, av = np.zeros(144), big.mean(0)
    for u in range(36, 144, 6):
        o[u:u + 6] = big[int(sharpe(big[:, u - 36:u]).argmax()), u:u + 6]
    R |= dict(wf_is=sharpe(o[36:120]), wf_post=sharpe(o[120:]), avg_is=sharpe(av[36:120]), avg_post=sharpe(av[120:]))
    # насколько соседние узлы сетки похожи: оправдывает шаг 6%
    e = net[1]; key = {tuple(q): n for n, q in enumerate(ij)}; nb = [(n, key[(q[0], q[1] + 1)]) for q, n in key.items() if (q[0], q[1] + 1) in key and P[q[1]] >= 2 * P[q[0]]]; nb = [nb[i] for i in rng.choice(len(nb), 400)]
    R["neighbour_corr"] = float(np.median([np.corrcoef(e[u, is_], e[w, is_])[0, 1] for u, w in nb])); pd.DataFrame([R]).to_csv(RES / f"validation_{tf}.csv", index=False, float_format="%.5g"); print(pd.Series(R).to_string(), flush=True)



def mirrors(tf):
    M = np.load(WORK / f"mir_{tf}.npy"); mr = []
    for i, k in enumerate(KEYS):
        for lb, z in (("среднее по видам", M[:, i].mean(1)), ("максимум по видам", M[:, i].max(1))):
            mr.append(dict(tf=tf, stat=k, agg=lb, market=z[0], mirror_mean=z[1:].mean(), mirror_max=z[1:].max(), q95=np.quantile(z[1:], .95), mirrors=len(z) - 1, p=((z[1:] >= z[0]).sum() + 1) / len(z)))
    return mr


if __name__ == "__main__":
    warnings.simplefilter("ignore"); np.seterr(all="ignore")
    if sys.argv[1] == "collect":
        for n in ("types", "horizon", "sides", "validation"):
            pd.concat(pd.read_csv(RES / f"{n}_{t}.csv") for t in TFS).to_csv(RES / f"{n}.csv", index=False); [(RES / f"{n}_{t}.csv").unlink() for t in TFS]
    elif sys.argv[1] == "mirrors":
        pd.DataFrame([r for t in TFS for r in mirrors(t)]).to_csv(RES / "mirrors.csv", index=False, float_format="%.4g")
    else:
        main(sys.argv[1])
