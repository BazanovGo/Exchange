"""35 обязательных графиков. Одно описание на plotly идёт и в HTML, и в PNG для PDF и ноутбука."""
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from vince_mc import paths, setup, states
from vince_models import *

RED, INK, GR, LG, ROSE = "#8B1A1A", "#1E1E1E", "#6B6B6B", "#B9B9B9", "#C98B8B"
DIV = [[0, RED], [.5, "#FFFFFF"], [1, "#2B2B2B"]]; SEQ = [[0, "#FFFFFF"], [1, RED]]
SHORT = dict(zip(SYS, ["SAR H4", "SMA H4", "EMA H4", "BB H4", "BB H1", "DON H1"])); SHORT["PORT"] = "Портфель"
LS = dict(SAR_H4=(INK, "solid"), SMA_H4=(GR, "solid"), EMA_H4=(GR, "dot"), BB_H4=(ROSE, "solid"), BB_H1=(ROSE, "dot"), DON_H1=(LG, "solid"), PORT=(RED, "solid"))
FIG = []
SUBS = ["Серии прибылей", "Серии убытков", "Коэффициент Шарпа", "Ожидание, R (обрезано на 0,4)", "SAR H4: SMA и стоп", "BB H1: период и ширина", "Все дни", "Дни убытка портфеля", "Рост в год, %", "Максимальная просадка, %", "Доля сделок, %"]


def style(f, x="", y="", h=520, **k):
    f.update_layout(template="none", height=h, width=1100, font=dict(family="Liberation Sans, Arial, sans-serif", size=15, color=INK), paper_bgcolor="white", plot_bgcolor="white", margin=dict(l=90, r=40, t=40, b=75), legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(size=14)), **k)
    f.update_xaxes(gridcolor="#ECECEC", zeroline=False, linecolor="#999", ticks="outside", tickcolor="#999", automargin=True); f.update_yaxes(gridcolor="#ECECEC", zeroline=False, linecolor="#999", automargin=True)
    if x:
        f.update_xaxes(title_text=x)
    if y:
        f.update_yaxes(title_text=y)
    if len(f.data) and any(getattr(d, "yaxis", None) == "y6" for d in f.data):              # сетка 2×3: подписи осей только по краям
        f.update_xaxes(title_text="", row=1); [f.update_yaxes(title_text="", col=c) for c in (2, 3)]
    return f


def add(n, slug, title, f, note):
    assert len(f.data), title
    sub = [a for a in f.layout.annotations if a.yref == "paper" and a.y > .3 and a.text in list(SHORT.values()) + SUBS]; h = f.layout.height + 50; f.update_layout(height=h, margin=dict(t=118 if sub else 92), title=dict(text=f"<b>{title}</b>", x=0, xref="paper", xanchor="left", y=1 - 20 / h, yanchor="top", font=dict(size=19)), legend=dict(y=1 + (34 if sub else 6) / (h - 190)))
    f.update_xaxes(title_standoff=8); f.update_yaxes(title_standoff=10)
    FIG.append(dict(n=n, slug=f"{n:02d}_{slug}", title=title, fig=f, note=note))


def oosline(f, **k):
    f.add_vline(x=pd.Timestamp("2025-01-01").timestamp() * 1000, line=dict(color=INK, width=1, dash="dash"), **k)


def line(f, x, y, nm, c=INK, dash="solid", w=2, **k):
    f.add_trace(go.Scatter(x=x, y=y, name=nm, mode="lines", line=dict(color=c, dash=dash, width=w), **k.pop("tr", {})), **k)


def grid6(vert=.11, **k):
    return make_subplots(2, 3, subplot_titles=[SHORT[s] for s in SYS], vertical_spacing=.15, horizontal_spacing=.06, **k)


def heat(z, x, y, scale=DIV, mid=0., fmt=".2f", unit="", **k):
    z = np.asarray(z, float); m = np.nanmax(np.abs(z - (mid or 0))) if mid is not None else None; a = dict(zmin=mid - m, zmax=mid + m) if mid is not None else {}
    f = go.Figure(go.Heatmap(z=z, x=x, y=y, colorscale=scale, texttemplate="%{z:" + fmt + "}", textfont=dict(size=12), colorbar=dict(title=unit, thickness=14), xgap=2, ygap=2, hovertemplate="%{y} · %{x}: %{z:" + fmt + "}<extra></extra>", **{**a, **k})); f.update_yaxes(autorange="reversed", type="category"); f.update_xaxes(type="category"); return f


def pc(v, d=1):
    return f"{100 * v:.{d}f}%".replace(".", ",").replace("-", "−")


def nm(v, d=2):
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def build():
    T, F = load(); D = streams(T, F); TS = trade_streams(T); X = pd.DataFrame({o: D[o].R for o in OBJ}); idx = X.index; E = np.cumprod(1 + Q0 * X); U = E / E.cummax() - 1; t = lambda f: pd.read_csv(TAB / f)
    st = t("02_statistics.csv"); P = lambda o, per: st[(st.object if "object" in st else st.system).eq(o) & st.asset.eq("CORE") & st.period.eq(per)].iloc[0]; pall, pis, pos = P("PORT", "ALL"), P("PORT", "IS"), P("PORT", "2025-26")
    base = "Каждая сделка рискует 1% капитала на 1 R (3 ATR), у портфеля по 1/6% на систему. Издержки по варианту C."
    for n, slug, title, log in ((1, "equity", "Кривая капитала", False), (2, "log_equity", "Кривая капитала в логарифмической шкале", True)):
        f = go.Figure()
        for o in SYS + ["PORT"]:
            line(f, idx, E[o], SHORT[o], *LS[o], w=3 if o == "PORT" else 1.6)
        style(f, "Дата", "Капитал, начало = 1"); oosline(f, annotation_text="проверка", annotation_position="bottom right"); f.update_yaxes(type="log", tickvals=[.6, .8, 1, 1.5, 2, 3, 5, 8, 12]) if log else 0
        add(n, slug, title, f, f"{base} Портфель вырос в {nm(E.PORT.iloc[-1], 1)} раза, это {pc(pall.cagr)} в год." if not log else f"На логарифмической шкале одинаковый наклон означает одинаковый темп роста. У SAR и BB H4 после 2025 года наклон почти нулевой, портфель растёт за счёт SMA и EMA.")
    f = go.Figure(go.Scatter(x=idx, y=100 * U.PORT, name="Портфель", fill="tozeroy", mode="lines", line=dict(color=RED, width=1.2), fillcolor="rgba(139,26,26,.25)")); line(f, idx, 100 * U.SMA_H4, "SMA H4", GR, w=1.2); line(f, idx, 100 * U.DON_H1, "DON H1", LG, w=1.2); oosline(f)
    add(3, "underwater", "Просадка от максимума", style(f, "Дата", "Просадка, %"), f"Портфель падал от максимума не глубже {pc(pall.maxdd)}, отдельные системы — до {pc(P('DON_H1', 'ALL').maxdd, 0)}. Под водой портфель проводит {pc(pall.time_under_water, 0)} дней, самая долгая просадка длилась {int(pall.max_dd_days)} торговых дней.")
    m = (1 + Q0 * X.PORT).groupby([idx.year, idx.month]).prod().unstack() - 1; mo = "янв фев мар апр май июн июл авг сен окт ноя дек".split(); g = (1 + Q0 * X.PORT).resample("ME").prod() - 1
    add(4, "monthly", "Доходность портфеля по месяцам", style(heat(100 * m, mo, [str(y) for y in m.index], fmt=".1f", unit="%"), "Месяц", "Год", 560), f"Прибыльных месяцев {pc((g > 0).mean(), 0)}. Лучший месяц {pc(g.max())}, худший {pc(g.min())}.")
    a = (1 + Q0 * X).groupby(idx.year).prod() - 1; f = go.Figure()
    f.add_bar(x=[str(y) for y in a.index], y=100 * a.PORT, name="Портфель", marker_color=[RED if y >= 2025 else INK for y in a.index], text=[pc(v, 0) for v in a.PORT], textposition="outside", showlegend=False); f.add_bar(x=[None], y=[None], name="2015–2024", marker_color=INK); f.add_bar(x=[None], y=[None], name="2025–2026", marker_color=RED)
    add(5, "annual", "Доходность портфеля по годам", style(f, "Год (2026 — по 15 декабря)", "Доходность, %", barmode="overlay"), f"Убыточных лет {int((a.PORT < 0).sum())} из {len(a)}. Лучший год — {a.PORT.idxmax()}, {pc(a.PORT.max(), 0)}: прибыль сосредоточена в годах сильных трендов.")
    f = grid6()
    for k, s in enumerate(SYS):
        r = TS[s].R.clip(-3, 5); f.add_histogram(x=r, xbins=dict(start=-3, end=5, size=.2), histnorm="percent", marker_color=GR, row=k // 3 + 1, col=k % 3 + 1, name="Сделки", showlegend=k == 0); f.add_vline(x=TS[s].R.mean(), line=dict(color=RED, width=2), row=k // 3 + 1, col=k % 3 + 1)
    line(f, [None], [None], "Среднее", RED); w = P("SMA_H4", "ALL"); add(6, "trade_distribution", "Распределение результатов сделок", style(f, "Результат, R", "Доля, %", 620), f"Все системы теряют часто и мало, а зарабатывают редко и много. У SMA прибыльны {pc(w.win_rate, 0)} сделок, средняя прибыль в {nm(w.payoff, 1)} раза больше среднего убытка. Крайние столбцы собирают хвосты за −3 R и +5 R.")
    f = go.Figure()
    for o in SYS:
        r = np.sort(TS[o].R); i = np.unique(np.linspace(0, len(r) - 1, 500).astype(int)); line(f, r[i], 100 * (i + 1) / len(r), SHORT[o], *LS[o])
    f.add_vline(x=0, line=dict(color=INK, width=1, dash="dash")); f = style(f, "Результат сделки, R", "Доля сделок не лучше, %"); f.update_xaxes(range=[-3, 5]); add(7, "cumulative_pnl", "Накопленное распределение результата сделки", f, f"Пересечение с нулём показывает долю убыточных сделок: от {pc(1 - max(P(s, 'ALL').win_rate for s in SYS), 0)} до {pc(1 - min(P(s, 'ALL').win_rate for s in SYS), 0)}.")
    f = grid6()
    for k, s in enumerate(SYS):
        d = T[T.system == s]; d = d.sample(min(len(d), 700), random_state=1)
        for lab, c, q in (("Прибыль", INK, d[d.R > 0]), ("Убыток", RED, d[d.R <= 0])):
            f.add_scatter(x=-q.mae_R.clip(-3), y=q.mfe_R.clip(upper=6), mode="markers", marker=dict(size=4, color=c, opacity=.45), name=lab, showlegend=k == 0, row=k // 3 + 1, col=k % 3 + 1)
    d = T[T.R > 0]; add(8, "mae_mfe", "Худший и лучший ход внутри сделки", style(f, "Худший ход, R", "Лучший ход, R", 640), f"Показано до 700 случайных сделок на систему. Прибыльные сделки редко уходят глубоко в минус: у {pc((d.mae_R > -.5).mean(), 0)} худший ход меньше 0,5 R. Убыточные отдают в среднем {nm(T[T.R <= 0].mfe_R.mean())} R бумажной прибыли.")
    f = make_subplots(1, 2, subplot_titles=["Серии прибылей", "Серии убытков"], shared_yaxes=True); ml = {}
    for j, sg in enumerate((1, -1)):
        for s in SYS:
            L = []
            for _, g in T[T.system == s].sort_values("entry").groupby("asset"):
                v = (g.R > 0).to_numpy() == (sg > 0); c = np.diff(np.r_[0, v.astype(int), 0]); L += list(np.flatnonzero(c == -1) - np.flatnonzero(c == 1))
            L = np.array(L); ml[s, sg] = L.max(); k = np.arange(1, 21); line(f, k, [100 * (L >= i).mean() if (L >= i).any() else None for i in k], SHORT[s], *LS[s], row=1, col=j + 1, tr=dict(showlegend=j == 0))
    f = style(f, "Длина серии, сделок", ""); f.update_yaxes(type="log", tickvals=[.1, 1, 10, 100]); f.update_yaxes(title_text="Доля серий не короче, %", col=1); add(9, "streaks", "Длина серий прибылей и убытков", f, f"Внутри одного рынка самая длинная серия убытков у SMA — {ml['SMA_H4', -1]} сделок, у BB H4 — {ml['BB_H4', -1]}. Линии почти прямые: серии укорачиваются с постоянным темпом, как при независимых сделках.")
    c = t("04_conditional_expectancy.csv"); q = c[(c.period == "IS") & c.after.isin(["win", "loss"])].copy(); q["d"] = q.expectancy_R - q.base_R; q["row"] = q.system.map(SHORT) + q.after.map(dict(win=", прибыли", loss=", убытки")); z = q.pivot(index="row", columns="streak", values="d").loc[[SHORT[s] + a for s in SYS for a in (", прибыли", ", убытки")]]; h = heat(z.clip(-.6, .6), [str(i) for i in z.columns], list(z.index), fmt=".2f", unit="R")
    add(10, "conditional_expectancy", "Ожидание после серии: отклонение от среднего системы, до 2025 года", style(h, "Длина предыдущей серии, сделок", "", 620), f"Цвет показывает прибавку к среднему, R. Клетки пустые, если наблюдений меньше 10. После поправки на множественность значимых клеток {int((c.bh < .05).sum())}: яркие пятна справа держатся на десятках сделок.")
    ac = t("03_acf.csv"); f = go.Figure(); w = ac.groupby(["series", "lag"]).acf.mean().unstack(0); [line(f, w.index, w[k], l, c0, d0) for k, l, c0, d0 in (("R", "Результат", RED, "solid"), ("знак", "Знак", INK, "solid"), ("модуль", "Модуль", GR, "dot"))]; b = ac.groupby(["system", "asset"]).band.first().mean(); [f.add_hline(y=v, line=dict(color=LG, dash="dash")) for v in (b, -b)]
    dp = t("03_dependence.csv"); add(11, "acf", "Автокорреляция сделок, среднее по 36 парам «система × рынок»", style(f, "Лаг, сделок", "Корреляция"), f"Пунктир — средняя граница 95% для одной пары. Из {int(dp.p_runs.notna().sum())} серийных тестов поправку Холма прошли {int((dp.holm_runs < .05).sum())}. Прошлый результат не помогает предсказать следующий.")
    roll = {}
    for n, slug, title, lab, fn in ((12, "rolling_expectancy", "Скользящее ожидание, 200 сделок", "Ожидание, R", lambda r: r.rolling(200).mean()), (13, "rolling_pf", "Скользящий Profit Factor, 200 сделок", "Profit Factor", lambda r: r.clip(lower=0).rolling(200).sum() / -r.clip(upper=0).rolling(200).sum())):
        f = grid6()
        for k, s in enumerate(SYS):
            w = 100 if s == "EMA_H4" else 200; v = fn(TS[s].R) if w == 200 else (TS[s].R.rolling(100).mean() if n == 12 else TS[s].R.clip(lower=0).rolling(100).sum() / -TS[s].R.clip(upper=0).rolling(100).sum()); roll[n, s] = v; i = np.unique(np.linspace(0, len(v) - 1, 900).astype(int)); line(f, TS[s].exit.iloc[i], v.iloc[i], "Окно", RED, w=1.6, row=k // 3 + 1, col=k % 3 + 1, tr=dict(showlegend=False)); f.add_hline(y=0 if n == 12 else 1, line=dict(color=INK, width=1, dash="dash"), row=k // 3 + 1, col=k % 3 + 1)
        line(f, [None], [None], "Скользящее окно", RED); line(f, [None], [None], "Граница безубыточности", INK, "dash", 1); sh = {s: float((roll[n, s].dropna() < (0 if n == 12 else 1)).mean()) for s in SYS}
        add(n, slug, title, style(f, "Дата", lab, 620), f"У EMA окно 100 сделок: их мало. Доля окон ниже безубыточности: DON {pc(sh['DON_H1'], 0)}, BB H1 {pc(sh['BB_H1'], 0)}, SAR {pc(sh['SAR_H4'], 0)}." if n == 12 else "Profit Factor выше 1 означает прибыль после издержек. DON весь период держится возле единицы, у него нет запаса на ошибку в издержках.")
    f = go.Figure(); v = X.rolling(250).mean() / X.rolling(250).std() * 252 ** .5; [line(f, idx, v[o], SHORT[o], *LS[o], w=2.6 if o == "PORT" else 1.2) for o in ("SMA_H4", "BB_H1", "PORT")]; f.add_hline(y=0, line=dict(color=INK, width=1, dash="dash")); oosline(f); add(14, "rolling_sharpe", "Скользящий коэффициент Шарпа, 250 дней", style(f, "Дата", "Шарп, годовой"), f"У портфеля годовой Шарп колеблется от {nm(v.PORT.min(), 1)} до {nm(v.PORT.max(), 1)}. Отрицательным он был в {pc((v.PORT.dropna() < 0).mean(), 0)} окон. По одному году о качестве системы судить нельзя.")
    rf = pd.read_pickle(WORK / "rolling_f.pkl"); f = grid6()
    for k, s in enumerate(SYS):
        for w, c0, l in ((100, LG, "100 сделок"), (300, INK, "300 сделок"), (0, RED, "Вся прошлая история")):
            r = rf[(rf.system == s) & (rf.window == w)]; f.add_scatter(x=r.date, y=100 * r.q.clip(upper=.4), mode="lines", line=dict(color=c0, width=1.5), name=l, legendgroup=l, showlegend=k == 0, row=k // 3 + 1, col=k % 3 + 1) if len(r) else 0
    r = rf[(rf.window == 100)]; add(15, "rolling_f", "Скользящее optimal f", style(f, "Дата", "Риск на 1 R, %", 640), f"Шкала — риск на 1 R при полном f, обрезана на 40%. На окне 100 сделок f равно нулю в {pc((r.q.dropna() == 0).mean(), 0)} случаев и меняется в разы за несколько месяцев. Подстраивать размер под такую оценку нельзя.")
    of = pd.read_csv(RUN / "08_Optimal_F.csv"); of = of[of.unit == "день"]; fo = t("06_optimal_f.csv"); fo = fo[fo.unit == "день"].set_index(["object", "period"]); C = pd.read_csv(TAB / "08_cost_of_f_error.csv"); qf = q_opt(X.PORT[idx < OOS].to_numpy())
    sf = t("28_dd_surface.csv"); per2 = (("IS", INK, "solid", "до 2025"), ("2025-26", RED, "solid", "2025–2026"))
    for n, slug, title, col, lab in ((16, "f_twr", "Optimal f и итоговый капитал TWR", "log10_TWR", "log₁₀ TWR"), (17, "f_growth", "Optimal f и геометрический рост", "G", "Рост в год, %"), (18, "f_drawdown", "Optimal f и максимальная просадка", "maxdd", "Просадка, %")):
        f = make_subplots(1, 3, subplot_titles=[SHORT[s] for s in ("SAR_H4", "SMA_H4", "PORT")])
        for j, s in enumerate(("SAR_H4", "SMA_H4", "PORT")):
            for p, c0, d0, l in per2:
                r = of[(of.object == s) & (of.period == p) & (of.q_per_R <= .2)]; y = r[col] if n == 16 else 100 * r[col] if n == 18 else 100 * ((1 + r.G) ** 252 - 1); line(f, 100 * r.q_per_R, y, l, c0, d0, row=1, col=j + 1, tr=dict(showlegend=j == 0))
                f.add_vline(x=100 * fo.loc[(s, p), "q_full"], line=dict(color=c0, width=1, dash="dot"), row=1, col=j + 1)
        f = style(f, "Риск на 1 R, % капитала", ""); f.update_yaxes(title_text=lab, col=1); f.update_yaxes(range=[-80, 400], row=1) if n == 17 else 0
        k = C[(C.object == "PORT") & (C.period == "2025-26")].set_index("multiple_of_f")
        note = {16: f"Точки — максимумы, пунктир. У SAR полное f упало с {pc(fo.loc[('SAR_H4', 'IS'), 'q_full'])} до {pc(fo.loc[('SAR_H4', '2025-26'), 'q_full'])}. Кто торговал прошлым f, попал правее нового максимума.", 17: f"Рост симметричен возле максимума, но справа быстро уходит в минус. Портфель на полном f, найденном до 2025 года, в 2025–2026 рос на {pc(np.exp(k.loc[1, 'log_growth_per_year']) - 1, 0)} в год, на половине f — на {pc(np.exp(k.loc[.5, 'log_growth_per_year']) - 1, 0)}.", 18: f"Просадка растёт почти линейно по f, а рост замедляется. У портфеля в 2025–2026 полное прошлое f дало просадку {pc(k.loc[1, 'maxdd'], 0)}, четверть f — {pc(k.loc[.25, 'maxdd'], 0)}."}[n].replace("Точки — максимумы, пунктир.", "Пунктир отмечает максимумы роста.")
        add(n, slug, title, f, note)
    z = sf[sf.candidate == "Equal Weight"].groupby("f_share")[["p_half", "dd25", "dd50", "dd70"]].max(); f = go.Figure(); [line(f, z.index, 100 * z[k], l, c0, d0) for k, l, c0, d0 in (("dd25", "Просадка > 25%", LG, "solid"), ("dd50", "Просадка > 50%", INK, "solid"), ("p_half", "Капитал ≤ половины начального", RED, "solid"), ("dd70", "Просадка > 70%", GR, "dot"))]
    pr = pd.read_parquet(RAW / "mc_probabilities.parquet"); gp = lambda o, me, mo, hz, ev: pr[(pr.object == o) & (pr.method == me) & (pr.model == mo) & (pr.horizon == hz) & (pr.event == ev)].iloc[0]
    add(19, "f_ruin", "Optimal f и риск разорения за год", style(f, "Доля полного f", "Вероятность, %"), f"Портфель, худшая из пяти моделей Monte Carlo на данных до 2025 года. На полном f вероятность потерять половину капитала за год {pc(z.p_half.iloc[-1], 0)}, при четверти f — {pc(np.interp(.25, z.index, z.p_half), 1)}.")
    fit = (idx < OOS); S = D["PORT"]; Z, sz = returns(S, fit); stt = states(idx, F); j = [MODELS.index("ATR Sizing")]; H = np.arange(21, 1261, 21); k, _ = setup(Z[:, j * 1], sz[j], stt, S.R.to_numpy(), 20, 504); e = paths(k["X"], np.array([False]), k["sizes"], k["sgn"], H, 20000, 3, 20, SEED, k["mu"], k["sd"], k["ztab"], stt, k["P"], k["lists"], k["lens"], k["pe"], k["shock"])[0][:, 0]; Y = np.percentile(e, [1, 5, 25, 50, 75, 95, 99], axis=1); x = np.r_[0, H] / 252; f = go.Figure()
    for a0, b0, l, c0 in ((0, 6, "1–99%", "rgba(139,26,26,.10)"), (1, 5, "5–95%", "rgba(139,26,26,.18)"), (2, 4, "25–75%", "rgba(139,26,26,.32)")):
        f.add_scatter(x=np.r_[x, x[::-1]], y=np.r_[1, Y[b0], Y[a0][::-1], 1], fill="toself", fillcolor=c0, line=dict(width=0), name=l, hoverinfo="skip")
    line(f, x, np.r_[1, Y[3]], "Медиана", INK, w=2.5); add(20, "mc_fan", "Monte Carlo: веер капитала портфеля", style(f, "Лет", "Капитал, начало = 1"), f"Стационарный бутстрап истории 2015–2026, 1% на 1 R. Через 5 лет медиана {nm(Y[3, -1])}, диапазон 5–95% от {nm(Y[1, -1])} до {nm(Y[5, -1])}. Веер верен, если преимущество останется таким же.")
    mq = pd.read_parquet(RAW / "mc_quantiles.parquet"); f = go.Figure(); lv = [5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90]
    for mo_, c0, d0 in (("ATR Sizing", LG, "solid"), ("0.25 Optimal F", GR, "solid"), ("0.50 Optimal F", INK, "solid"), ("1.00 Optimal F", RED, "solid")):
        line(f, lv, [100 * gp("PORT", "bootstrap", mo_, "1 г.", f"DD≥{l}%").p for l in lv], mo_, c0, d0, tr=dict())
    add(21, "mc_drawdown", "Monte Carlo: вероятность достичь просадки за год", style(f, "Просадка, %", "Вероятность, %"), f"Портфель, бутстрап, 100 000 путей на модель. При 1% на 1 R просадка от 20% встречается в {pc(gp('PORT', 'bootstrap', 'ATR Sizing', '1 г.', 'DD≥20%').p)} лет, при полном f — в {pc(gp('PORT', 'bootstrap', '1.00 Optimal F', '1 г.', 'DD≥20%').p, 0)}.")
    q = sf[(sf.candidate == "Equal Weight") & (sf.method == "bootstrap")]; q = q[q.f_share.round(3).isin(sorted(q.f_share.round(3).unique())[4::3])]; cc = [c for c in sf if c.startswith("dd")]; add(22, "ruin_surface", "Поверхность риска: доля f и глубина просадки за год", style(heat(100 * q[cc].T, [nm(v) for v in q.f_share], [f"> {c[2:]}%" for c in cc], SEQ, None, ".0f", "%"), "Доля полного f", "Просадка"), "Равные доли, данные до 2025 года. Граница риска 5% пересекает лимит просадки 15% примерно на десятой доле f, лимит 40% — чуть выше четверти.")
    g = t("15_parameter_grid.csv"); f = make_subplots(1, 2, subplot_titles=["SAR H4: SMA и стоп", "BB H1: период и ширина"], horizontal_spacing=.14)
    for j, (s, a0, b0, fx_) in enumerate((("SAR_H4", "trend", "stop", dict(step=.01)), ("BB_H1", "period", "mult", dict(hold=10)))):
        d = g[(g.system == s) & (g.period == "ALL") & np.logical_and.reduce([g["p_" + k] == v for k, v in fx_.items()])].pivot(index="p_" + b0, columns="p_" + a0, values="sharpe"); f.add_heatmap(z=d.to_numpy(), x=[f"{v:g}" for v in d.columns], y=[nm(v, 1) for v in d.index], colorscale=SEQ, zmin=0, zmax=2, texttemplate="%{z:.2f}", showscale=j == 1, colorbar=dict(title="Шарп"), row=1, col=j + 1, xgap=2, ygap=2)
    f = style(f); f.update_xaxes(type="category"); f.update_yaxes(type="category"); f.update_xaxes(title_text="Период SMA, баров"); f.update_yaxes(title_text="Стоп, ATR", col=1); f.update_yaxes(title_text="Ширина, σ", col=2); add(23, "parameter_heatmap", "Устойчивость параметров, 2015–2026", f, "Соседние настройки SAR дают близкий результат — плато, а не одиночный пик. У BB H1 результат заметно зависит от ширины канала: при 1,5 σ Шарп близок к нулю.")
    W = pd.read_pickle(WORK / "wf_curves.pkl"); f = go.Figure(); ws = t("16_walk_forward_summary.csv"); r = {}
    for mo_, c0, l in (("rolling", GR, "Переподбор на 3 годах"), ("anchored", INK, "Переподбор на всей истории"), ("fixed", RED, "Без переподбора")):
        y = sum((W[s, "anchored" if mo_ == "fixed" else mo_]["fixed" if mo_ == "fixed" else "R"]).reindex(idx[idx >= "2018-01-01"], fill_value=0) for s in SYS) / 6; y = y[y.index >= "2018"]; r[mo_] = sharpe(y); line(f, y.index, np.cumprod(1 + Q0 * y), l, c0)
    add(24, "walk_forward", "Walk-forward: портфель шести систем", style(f, "Дата", "Капитал, начало 2018 = 1"), f"Каждый год настройки выбираются заново по прошлому. Шарп без переподбора {nm(r['fixed'])}, при подборе на всей истории {nm(r['anchored'])}, на трёх годах {nm(r['rolling'])}. Переподбор результата не улучшил.")
    f = make_subplots(1, 2, subplot_titles=["Коэффициент Шарпа", "Ожидание, R (обрезано на 0,4)"]); io = t("19_is_oos.csv")
    for p, c0, l in (("IS", INK, "до 2025"), ("OOS", ROSE, "2025"), ("FINAL", RED, "2026")):
        d = io[io.period == p].set_index("object").loc[OBJ]; f.add_bar(x=[SHORT[o] for o in OBJ], y=d.sharpe, name=l, marker_color=c0, row=1, col=1); f.add_bar(x=[SHORT[o] for o in OBJ], y=d.expectancy_R.clip(upper=.4), customdata=d.expectancy_R, hovertemplate="%{customdata:.3f} R", name=l, marker_color=c0, showlegend=False, row=1, col=2)
    add(25, "is_oos", "До 2025 года, 2025 и 2026 годы", style(f), "Преимущество SAR и обоих BB после 2024 года упало в несколько раз. SMA и EMA сохранили результат, но у EMA всего 74 сделки. Столбцы ожидания обрезаны на 0,4 R.")
    s_ = pd.read_csv(RUN / "10_Stress_Tests.csv"); pick = ["база C", "Expectancy −30%", "Expectancy −50%", "Win Rate −5 п.п.", "Average Win −20%", "Average Loss +20%", "Largest Loss ×10", "Комиссия ×3", "Проскальзывание +2 шаг.", "Пропуск 25% сигналов", "Разрыв цены, 3% сделок", "Задержка 1 бар", "Без 10 лучших", "Без верхних 5% прибылей", "Без лучшего года"]; z = s_[s_.period == "ALL"].pivot(index="scenario", columns="object", values="sharpe").loc[pick, OBJ]; add(26, "stress", "Стресс-тесты: коэффициент Шарпа, 2015–2026", style(heat(z.clip(-2, 2), [SHORT[o] for o in OBJ], pick, unit="Шарп"), "", "", 700), "Крайний убыток сам по себе не страшен. Опаснее падение доли прибыльных на 5 п.п. и рост издержек: они ломают часовые системы, а с ними и портфель.")
    rg = t("20_regimes.csv"); rows = [("trend", "тренд вверх"), ("trend", "тренд вниз"), ("trend", "боковик"), ("ATR", "верхняя треть"), ("ATR", "нижняя треть"), ("VOLCH", "верхняя треть"), ("VOLCH", "нижняя треть"), ("LIQ", "верхняя треть"), ("LIQ", "нижняя треть")]; lab = ["Тренд вверх", "Тренд вниз", "Боковик", "Волатильность высокая", "Волатильность низкая", "Волатильность растёт", "Волатильность сжимается", "Ликвидность высокая", "Ликвидность низкая"]; z = [[(lambda v: v.expectancy_R.iloc[0] if len(v) else np.nan)(rg[(rg.object == o) & (rg.key == a) & (rg.state == b) & (rg.period == "ALL")]) for o in OBJ] for a, b in rows]; tt = t("20_regime_tests.csv"); add(27, "regimes", "Ожидание сделки по режимам рынка, 2015–2026", style(heat(np.clip(z, -.6, .6), [SHORT[o] for o in OBJ], lab, unit="R"), "", "", 560), f"Режим определён накануне входа, значения EMA обрезаны на 0,6 R. Из {int(tt.p_IS.notna().sum())} проверенных различий поправку Холма прошли {int((tt.holm_IS < .05).sum())}. Фильтр по режиму пока не обоснован.")
    co = t("23_correlations.csv"); f = make_subplots(1, 2, subplot_titles=["Все дни", "Дни убытка портфеля"], horizontal_spacing=.12)
    for j, k in enumerate(("дневные R", "дни убытка портфеля")):
        d = co[(co.period == "ALL") & (co.kind == k)].pivot(index="a", columns="b", values="value").loc[SYS, SYS]; f.add_heatmap(z=d.to_numpy(), x=[SHORT[s] for s in SYS], y=[SHORT[s] for s in SYS], colorscale=DIV, zmin=-1, zmax=1, texttemplate="%{z:.2f}", showscale=j == 1, colorbar=dict(title="Корреляция"), xgap=2, ygap=2, row=1, col=j + 1)
    f = style(f, h=500); f.update_yaxes(autorange="reversed"); add(28, "correlation", "Корреляция систем", f, "SMA и EMA — почти одна ставка: корреляция 0,84. Часовые системы связаны с ними слабо, поэтому сглаживают портфель, хотя сами зарабатывают мало.")
    fr = t("26_frontier.csv"); a = fr[fr.kind == "сумма весов 1"]; u = fr[fr.kind != "сумма весов 1"]; f = go.Figure(); line(f, 100 * a.sd, 100 * (a.ahpr - 1), "Сумма весов 1", INK); line(f, 100 * u.sd, 100 * (u.ahpr - 1), "Сумма весов не ограничена", RED); add(29, "frontier", "Эффективная граница Марковица, до 2025 года", style(f, "Стандартное отклонение дневного HPR, %", "Среднее дневное HPR − 1, %"), "Каждая система взята на собственном полном f. Когда сумма весов не ограничена, доход растёт пропорционально риску — это прямая из главы 7.")
    f = go.Figure(); line(f, 100 * a.sd, 100 * (a.ghpr - 1), "Сумма весов 1", INK); line(f, 100 * u.sd, 100 * (u.ghpr - 1), "Сумма весов не ограничена", RED); k = u.loc[u.ghpr.idxmax()]; f.add_scatter(x=[100 * k.sd], y=[100 * (k.ghpr - 1)], mode="markers+text", text=["Оптимум Винса"], textposition="top center", marker=dict(size=11, color=RED), name="Геометрический оптимум"); add(30, "geometric_frontier", "Геометрическая эффективная граница Винса, до 2025 года", style(f, "Стандартное отклонение дневного HPR, %", "Геометрическое среднее HPR − 1, %"), f"После вершины риск растёт, а рост капитала падает. Вершина требует дневного отклонения {nm(100 * k.sd, 1)}% капитала, что для реального счёта неприемлемо.")
    w = pd.read_csv(RUN / "11_Portfolio_Weights.csv"); order = list(dict.fromkeys(w.portfolio)); ru = dict(zip(order, ["Равные доли", "Равный риск", "Паритет риска", "Мин. дисперсия", "Макс. Шарп", "Макс. Сортино", "Макс. геом. рост", "Оптимум Винса", "Рост при просадке 25%"]))
    for n, slug, title, col, note in ((31, "allocation", "Веса систем в портфелях", "weight", "Подбор на данных до 2025 года обнулил SMA, EMA и DON. Именно SMA и EMA дали прибыль в 2025–2026, поэтому равные доли обошли все подобранные портфели."), (32, "risk_contribution", "Вклад систем в риск портфеля", "risk_contribution", "При равных долях больше всего риска несут SMA, EMA и DON. Паритет риска уравнивает вклад, но не повышает Шарп вне выборки.")):
        z = w.pivot(index="portfolio", columns="system", values=col).loc[order, SYS]; add(n, slug, title, style(heat(100 * z, [SHORT[s] for s in SYS], [ru[o] for o in order], SEQ, None, ".0f", "%"), "", "", 540), note)
    M = t("09_sizing_models.csv"); f = make_subplots(1, 2, subplot_titles=["Рост в год, %", "Максимальная просадка, %"], shared_yaxes=True, horizontal_spacing=.05)
    for p, c0, l in (("IS", INK, "до 2025"), ("2025-26", RED, "2025–2026")):
        d = M[(M.object == "PORT") & (M.period == p)].set_index("model").loc[MODELS]
        for j, k in enumerate(("cagr", "maxdd")):
            f.add_scatter(x=100 * d[k], y=MODELS, mode="markers", marker=dict(size=10, color=c0), name=l, showlegend=j == 0, row=1, col=j + 1)
    d = M[(M.object == "PORT") & (M.period == "2025-26")].set_index("model"); f = style(f, h=620); f.update_yaxes(autorange="reversed"); f.update_xaxes(title_text="% годовых", col=1); f.update_xaxes(title_text="% от максимума", col=2); add(33, "sizing", "Модели размера позиции: портфель", f, f"До 2025 года полное f выигрывало по росту. Потом оно дало {pc(d.cagr['1.00 Optimal F'], 0)} в год при просадке {pc(d.maxdd['1.00 Optimal F'], 0)}, а десятая доля f — {pc(d.cagr['0.10 Optimal F'], 0)} при {pc(d.maxdd['0.10 Optimal F'], 0)}.")
    f = go.Figure()
    for s in SYS:
        r = np.sort(TS[s].R)[::-1]; k = np.arange(1, len(r) + 1) / len(r) * 100; v = np.cumsum(r) / r.sum() * 100; i = k <= 20; j = np.unique(np.linspace(0, i.sum() - 1, 300).astype(int)); line(f, k[i][j], np.where(v[i][j] <= 800, v[i][j], np.nan), SHORT[s], *LS[s])
    f.add_hline(y=100, line=dict(color=INK, width=1, dash="dash")); f = style(f, "Лучшие сделки, % от числа", "Накопленная прибыль, % итога"); cr = t("13_critical_points.csv"); cr = cr[cr.period == "ALL"].set_index("object"); add(34, "largest_trades", "Вклад лучших сделок", f, f"Пунктир — весь итог системы. Чтобы обнулить прибыль, достаточно убрать {int(cr.best_trades_to_zero['EMA_H4'])} лучших сделок EMA ({pc(cr.best_trades_share['EMA_H4'])}), {int(cr.best_trades_to_zero['SMA_H4'])} у SMA ({pc(cr.best_trades_share['SMA_H4'])}) и {int(cr.best_trades_to_zero['DON_H1'])} у DON ({pc(cr.best_trades_share['DON_H1'])}). Пропуск сигналов здесь недопустим.")
    dp = t("11_deposits.csv"); dp = dp[(dp.object == "PORT") & (dp.period == "2025-26") & (dp.go_mult == 1) & (dp.model == "ATR Sizing")]; f = make_subplots(1, 2, subplot_titles=["Рост в год, %", "Доля сделок, %"]); line(f, dp.deposit, 100 * dp.cagr, "Целые контракты", RED, row=1, col=1); line(f, dp.deposit, 100 * dp.cagr_fractional, "Дробный размер, те же лимиты", INK, "dot", row=1, col=1); line(f, dp.deposit, 100 * dp.skipped_share, "Пропущено: меньше 1 контракта", GR, row=1, col=2); line(f, dp.deposit, 100 * dp.liquidity_capped, "Урезано по объёму", ROSE, row=1, col=2); f = style(f, "Депозит, руб."); f.update_xaxes(type="log", tickvals=[1e5, 1e6, 1e7, 1e8], ticktext=["100 тыс.", "1 млн", "10 млн", "100 млн"]); d1 = dp.set_index("deposit"); add(35, "scalability", "Масштабируемость капитала: портфель, 2025–2026", f, f"Сценарий: 1% на 1 R, условное обеспечение, заявка до 1% объёма бара. При 1 млн руб. пропускается {pc(d1.skipped_share[1e6], 0)} сделок, при 5 млн — {pc(d1.skipped_share[5e6], 0)}. На 100 млн по объёму урезано {pc(d1.liquidity_capped[1e8], 0)} сделок."); return sorted(FIG, key=lambda a: a["n"])


def main():
    import plotly.offline
    from playwright.sync_api import sync_playwright
    G = build(); out = RUN / "figures"; js = plotly.offline.get_plotlyjs(); pd.to_pickle([dict(n=g["n"], slug=g["slug"], title=g["title"], note=g["note"], json=g["fig"].to_json()) for g in G], WORK / "figures.pkl")
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("RV_CHROMIUM") or None); pg = b.new_page(); pg.set_content("<div id=a></div>"); pg.add_script_tag(content=js)
        for g in G:
            h = int(g["fig"].layout.height); u = pg.evaluate("async ([j,h])=>{const f=JSON.parse(j);const d=document.getElementById('a');await Plotly.newPlot(d,f.data,f.layout);return await Plotly.toImage(d,{format:'png',width:1100,height:h,scale:2})}", [g["fig"].to_json(), h]); import base64, io; from PIL import Image; Image.open(io.BytesIO(base64.b64decode(u.split(",")[1]))).convert("RGB").quantize(256, dither=Image.Dither.NONE).save(out / f"{g['slug']}.png", optimize=True)
        b.close()
    json.dump([{k: g[k] for k in ("n", "slug", "title", "note")} for g in G], open(TAB / "figures.json", "w"), ensure_ascii=False, indent=1); print(len(G), "графиков"); [print(g["n"], g["title"], "|", g["note"]) for g in G]


if __name__ == "__main__":
    main()
