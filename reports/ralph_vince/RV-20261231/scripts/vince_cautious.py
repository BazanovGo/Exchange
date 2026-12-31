"""Дополнение к разделу 13: размер, который держит лимит просадки, если преимущество слабее измеренного до 2025 года."""
from vince_profiles import *


def main():
    set_num_threads(4); T, F = load(); D = streams(T, F); idx = D["PORT"].index; st = states(idx, F); i = window(idx, "IS"); x = candidates(D)["Equal Weight"].to_numpy(); qf = q_opt(x[i]); Q = np.r_[np.arange(.001, .012, .0005), np.arange(.012, .034, .001)]; R = []
    for src, y, s in (("до 2025", x[i], st[i]), ("2015–2026", x, st), ("преимущество вдвое меньше", x - x.mean() / 2, st), ("без преимущества", x - x.mean(), st), ("2025–2026", x[~i], st[~i])):
        P = {me: mc(y, s, Q, [252], 40000, me)[1][0] for me in CHECK}
        for prof, (lim, a) in CFG["profiles"].items():
            for lab, keys in (("худший из пяти методов", CHECK), ("стационарный бутстрап", ["stationary"])):
                p = np.max([(P[k] > lim).mean(1) for k in keys], 0); ok = p <= a; q = float(np.interp(a, p[ok.sum() - 1:ok.sum() + 1], Q[ok.sum() - 1:ok.sum() + 1])) if 0 < ok.sum() < len(Q) else np.nan; z = perf(q * x[~i], False) if np.isfinite(q) else {}
                R.append(dict(source=src, methods=lab, profile=prof, limit=lim, risk_per_R=q, risk_per_trade=q / len(SYS), f_share_is=q / qf, expected_cagr_source=np.exp(np.log1p(q * y).mean() * 252) - 1, cagr_2025_26=z.get("cagr"), maxdd_2025_26=z.get("maxdd")))
    r = pd.DataFrame(R); r.to_csv(TAB / "31_cautious_profiles.csv", index=False); print(r.round(4).to_string())


if __name__ == "__main__":
    main()
