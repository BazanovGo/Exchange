"""Контроли движка: формулы книги, отсутствие будущего, учёт, плацебо со сдвигом сигнала."""
from vince_core import _run_bb, _run_target
from vince_models import *


def causal(a):
    s, m = a; x = Bars(m, TF[s]); n = len(x.t); bad = 0; rng = np.random.default_rng(SEED)
    full = bb_signal(x, PAR[s]) if s[:2] == "BB" else target(s, x, PAR[s])
    for c in rng.integers(n // 2, n - 1, 12):
        y = Bars(m, TF[s], x.b.iloc[:c + 1]); z = bb_signal(y, PAR[s]) if s[:2] == "BB" else target(s, y, PAR[s]); bad += not np.allclose(np.nan_to_num(z[-50:]), np.nan_to_num(full[c - 49:c + 1]))
    return dict(system=s, asset=m, cuts=12, mismatches=int(bad))


def placebo(a):
    """Сигнал циклически сдвинут на случайное число баров: частота и длительность сделок те же, связь с рынком разорвана."""
    s, m = a; x = Bars(m, TF[s]); p = PAR[s]; rng = np.random.default_rng(SEED + hash(m) % 1); n = len(x.t); out = []
    sig = bb_signal(x, p) if s[:2] == "BB" else target(s, x, p)
    for k in range(101):
        y = sig if k == 0 else np.roll(sig, rng.integers(n // 10, 9 * n // 10))
        rows, _ = _run_bb(y, 0, int(p[2]), float(p[3]), False, x.o, x.h, x.l, x.move, x.roll, x.f, x.atr, 0.) if s[:2] == "BB" else _run_target(y, 0, x.o, x.h, x.l, x.move, x.roll, x.f, x.atr, 0.)
        r = np.array(rows); out.append((len(r), (r[:, 3] / r[:, 5]).sum()))
    return s, m, out


def main():
    coin = np.array([2., -1.]); f = opt_f(coin); g = float(growth(coin, f)[0]) + 1; b = [dict(check="Монета 2:1, оптимальное f", expected=.25, got=f), dict(check="Монета 2:1, среднее геометрическое", expected=1.0606602, got=g), dict(check="Время до цели ×3 при G=1,005, дней (2.09б)", expected=220.2704, got=np.log(3) / np.log(1.005)), dict(check="Динамическое f, цель ×3, 20% активных (2.09в)", expected=125.2458, got=np.log(2 / .2 + 1) / np.log(1.01933)), dict(check="Доля перевода за 10 кварталов (8.02)", expected=.0220672315, got=1 - .8 ** .1), dict(check="Порог К-С при N=100, D=0,04 (4.01)", expected=.997, got=float(__import__("scipy.stats").stats.kstwobign.sf(.4)))]
    b = pd.DataFrame(b); b["ok"] = np.isclose(b.expected, b.got, rtol=2e-3); b.to_csv(TAB / "00_book_checks.csv", index=False); J = [(s, m) for s in SYS for m in CORE]
    with ProcessPoolExecutor(3) as e:
        c = pd.DataFrame(list(e.map(causal, J))); P = list(e.map(placebo, J))
    c.to_csv(TAB / "00_causality.csv", index=False); R = []
    for s in SYS:
        z = np.array([[r[1] for r in o] for q, _, o in P if q == s]).sum(0); n = np.array([[r[0] for r in o] for q, _, o in P if q == s]).sum(0); e = z / n; R.append(dict(system=s, gross_expectancy_R=e[0], placebo_mean_R=e[1:].mean(), placebo_sd=e[1:].std(), placebo_max=e[1:].max(), p=(1 + (e[1:] >= e[0]).sum()) / 101))
    R = pd.DataFrame(R); R.to_csv(TAB / "00_placebo.csv", index=False); print(b.to_string()); print("несовпадений при обрезке истории:", c.mismatches.sum(), "из", c.cuts.sum()); print(R.round(4).to_string())


if __name__ == "__main__":
    main()
