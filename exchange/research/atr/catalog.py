"""Каталог закономерностей: формула, выборка, эффект с 95% интервалом на IS / OOS / CTRL, ограничения, экономика, баллы.

Баллы 0–5 по семи критериям задания ставятся по правилам RULES; итог — среднее. Числа берутся из results/, формулировки — здесь."""
import json

import numpy as np
import pandas as pd

import lib

R = lib.RES
RULES = {
    "достоверность": "5 — BY q<0,01 на IS и p<0,01 на OOS и CTRL; 4 — подтверждено по протоколу; 3 — устойчиво, но на OOS или CTRL p>0,05; 1–2 — только IS; 0 — опровергнуто",
    "прогноз": "5 — |IC|>0,3 или R²>0,5; 4 — |IC| 0,1–0,3; 3 — 0,05–0,1; 2 — 0,02–0,05; 1 — слабее",
    "экономика": "5 — прибыль после stress-издержек на IS, OOS и CTRL и допуск по DSR; 4 — то же без DSR; 3 — уменьшает убыток или ошибку риска; 1–2 — эффект меньше издержек; 0 — убыток",
    "время": "5 — знак и величина одинаковы на IS, OOS, CTRL; 3 — знак одинаков, величина плавает; 1 — знак меняется",
    "универсальность": "5 — все инструменты и таймфреймы; 4 — 6 из 6 на своём таймфрейме; 3 — 5 из 6; 1–2 — меньше",
    "применимость": "5 — применимо как есть; 3 — как фильтр или поправка; 1 — только знание",
    "низкий риск переобучения": "5 — без подбора параметров, эффект на сетке — плато; 3 — подбор ограничен; 1 — результат зависит от выбора лучшей точки"}


def ci(b, t, k=1.0, d=3):
    e = abs(b / t) * 1.96 if t else np.nan; return f"{b * k:+.{d}f} [{(b - e) * k:+.{d}f}; {(b + e) * k:+.{d}f}]"


def build():
    ic = pd.read_parquet(R / "ic.parquet").set_index(["tf", "feature", "target", "h"]); ca = pd.read_csv(R / "causal_tests.csv").set_index(["tf", "feature", "target", "h"]); ev = pd.read_csv(R / "event_tests.csv").set_index(["test", "feature"])
    au = pd.read_csv(R / "data_audit.csv").set_index("ticker"); en = pd.read_csv(R / "ensembles.csv").set_index(["tf", "cls", "side", "cost"]); ab = pd.read_csv(R / "ablation.csv").astype({"value": str}).set_index(["tf", "cls", "param", "value"]).sort_index()
    st = pd.read_parquet(R / "states.parquet"); to = pd.read_parquet(R / "touch.parquet"); vf = pd.read_csv(R / "vol_forecast.csv"); mz = pd.read_csv(R / "strat_mirror_null.csv").set_index(["tf", "cls", "win"]); mm = pd.read_csv(R / "m10_momentum.csv"); mr = pd.read_csv(R / "micro_reversal.csv")
    tm = pd.read_csv(R / "trend_flat_vs_mirror.csv"); tm = tm[tm.inst == "CORE"].set_index(["tf", "metric"]); rq = pd.read_csv(R / "return_quantiles.csv"); ad = pd.read_csv(R / "adaptive_backtest.csv").set_index(["tf", "mode"]); ml = pd.read_csv(R / "ml_ml.csv")
    core = au.loc[list(lib.CORE)]; nb = {t: tuple(f"{int(core[f'bars_{w}'].sum() / lib.MIN[t]) if t == 'M1' else int(st[(st.tf == t) & (st.decile == -1) & (st.h == 1) & (st.period == p) & st.inst.isin(lib.CORE)].n.sum()):,}".replace(",", " ") for p, w in enumerate(("is", "oos", "ctrl"))) for t in ("M1", "M10", "H1", "D1")}
    rows = []

    def add(id_, name, formula, tf, n, eff, i, o, c, uni, econ, limits, verdict, *score):
        rows.append(dict(id=id_, закономерность=name, формула=formula, ТФ=tf, выборка=n, показатель=eff, IS=i, OOS=o, CTRL=c, инструменты=uni, смысл=econ, ограничения=limits, вердикт=verdict, **dict(zip(RULES, score)), балл=round(float(np.mean(score)), 2)))

    def from_ic(tf, f, y, h, src=ic, b="ic"):
        r = src.loc[(tf, f, y, h)]; return [ci(r[f"{b}_{w}"], r[f"t_{w}"]) for w in ("is", "oos", "ctrl")], f"{int(r.same_sign_is)} из 6"

    N = lambda t: "баров " + " / ".join(nb[t])
    e, u = from_ic("M1", "natr", "rv", 20); add("P1", "Уровень ATR предсказывает будущую волатильность", "corr_rank( ln(ATR14/C)[t], ln RV[t+1…t+20] )", "M1 (на M10, H1 — слабее)", N("M1"), "ранговый IC", *e, u, "масштаб риска, стопов и размера; направления не даёт", "внутримесячный IC; на M1 часть связи — суточный профиль; обычная RV20 почти так же сильна (IC " + f"{ic.loc[('M1', 'rv20', 'rv', 20)].ic_is:.2f})", "подтверждена", 5, 5, 3, 5, 5, 5, 5)
    g = lambda h, m, w: vf[(vf.h == h) & (vf.model == m) & (vf.win == w) & vf.inst.isin(lib.CORE)].r2.mean(); dm = vf[vf.model.eq("DM HAR+ATR против HAR") & (vf.h == 1) & vf.inst.isin(lib.CORE)].r2.mean()
    add("P2", "ATR дополняет HAR в прогнозе дневной волатильности", "ln RV[t+1] = HAR(1,5,22) + β·ln ATR(2,14,50)", "D1", "дней " + " / ".join(nb["D1"]), "R² HAR → HAR+ATR", *[f"{g(1, 'HAR', w):.3f} → {g(1, 'HAR+ATR', w):.3f}" for w in ("is", "oos", "ctrl")], "среднее по 6", f"точнее размер позиции; тест Диболда—Мариано на OOS+CTRL, средний t = {dm:.1f}", "на горизонтах 5 и 20 дней прирост незначим", "подтверждена на горизонте 1 день", 4, 5, 3, 5, 4, 5, 5)
    e, u = from_ic("M10", "fs_5_50", "rv", 3); add("P3", "Рост быстрого ATR к медленному предсказывает всплеск волатильности", "corr_rank( ln(ATR5/ATR50)[t], ln RV[t+1…t+3] )", "M10, M1", N("M10"), "ранговый IC", *e, u, "расширение стопа и уменьшение размера на ближайший час", "затухает к 20 барам; направления не даёт", "подтверждена", 5, 5, 3, 5, 5, 5, 5)
    q = lambda p, d: to[(to.tf == "H1") & (to.feature == "atr_pct250") & (to.period == p) & (to.decile == d) & np.isclose(to.k, 3) & to.inst.isin(lib.CORE)][["p_with", "p_against"]].mean().mean() * 100
    add("P4", "Один и тот же k·ATR достигается чаще после сжатия и реже после всплеска", "½·[P(ход вверх ≥ 3·ATR14) + P(ход вниз ≥ 3·ATR14)] за 100 баров | дециль перцентиля ATR", "H1 (то же на M1, M10; на D1 — у 3 из 5)", N("H1"), "P, нижний дециль → верхний, %", *[f"{q(p, 0):.0f} → {q(p, 9):.0f}" for p in (0, 1, 2)], "6 из 6", "стоп k·ATR при низком ATR выбивает чаще: k стоит увеличивать, при высоком — уменьшать", "следствие возврата ATR к среднему; асимметрии сторон нет", "подтверждена", 5, 5, 3, 5, 5, 5, 5)
    z = lambda w, s: rq[(rq.tf == "M10") & (rq.h == 10) & (rq.win == w) & (rq.state == s) & rq.inst.isin(lib.CORE)].p_abs3.mean() * 100
    add("P5", "Хвосты в единицах ATR толще при низком ATR", "P( |C[t+10]−C[t]| > 3·ATR·√10 | перцентиль ATR < 20 против > 80 )", "M10, H1", N("M10"), "P при ATR<20 → ATR>80, %", f"{z('is', 0):.1f} → {z('is', 2):.1f}", f"{z('post', 0):.1f} → {z('post', 2):.1f} (OOS+CTRL)", "вместе с OOS", "среднее по 6", "риск «дешёвых» стопов после сжатия занижен в разы", "часть эффекта механическая: ATR в знаменателе", "подтверждена", 4, 4, 3, 5, 5, 4, 5)
    e, u = from_ic("M10", "atr_z100", "cont", 10, ca, "b"); x = mm[(mm.feature == "atr_z100") & (mm.q == .8) & (mm.h == 10) & mm.inst.isin(lib.CORE)].groupby("win")[["gross_bp", "cost_base_bp"]].mean()
    add("P6", "На M10 ход продолжается охотнее при повышенном ATR", "slope( s·(C[t+10]−C[t])/(ATR·√10) ~ перцентиль z100(ln ATR14) ),  s = sign(C[t]−C[t−20])", "M10", N("M10"), "наклон, ATR·√h на весь размах перцентиля", *e, u, f"валовая сделка {x.gross_bp['is']:+.1f} / {x.gross_bp['oos']:+.1f} / {x.gross_bp['ctrl']:+.1f} б.п. при издержках ≈{x.cost_base_bp.mean():.1f} б.п.: сама по себе убыточна", "малый эффект; на H1 и D1 не наблюдается", "подтверждена статистически, экономически мала", 4, 2, 1, 4, 4, 3, 4)
    e, u = from_ic("M1", "ema_dist", "cont", 3, ca, "b"); x = mr[(mr.tf == "M1") & (mr.feature == "ema_dist") & (mr.h == 3) & mr.inst.isin(lib.CORE)].groupby("win")[["gross_open_bp", "cost_base_bp"]].mean()
    add("P7", "Микроразворот после растяжения цены от средней", "slope( s·(C[t+3]−C[t])/(ATR·√3) ~ перцентиль |C−EMA50|/ATR14 )", "M1", N("M1"), "наклон, ATR·√h", *e, u, f"вход по открытию: {x.gross_open_bp['is']:+.1f} / {x.gross_open_bp['oos']:+.1f} / {x.gross_open_bp['ctrl']:+.1f} б.п. при издержках ≈{x.cost_base_bp.mean():.1f} б.п.", "часть — отскок между bid и ask; канал Дончиана без ATR (don_pos) сильнее", "подтверждена статистически, неторгуема", 5, 2, 1, 4, 4, 1, 5)

    def from_ev(t, f):
        r = ev.loc[(t, f)]; return [ci(r[f"b_{w}"], r[f"t_{w}"], 100, 1) for w in ("is", "oos", "ctrl")], f"{int(r.same_sign_is)} из {int(r.n_inst)}", "событий " + " / ".join(f"{int(r[f'n_{w}']):,}".replace(",", " ") for w in ("is", "oos", "ctrl"))
    e, u, n = from_ev("break20|M1", "season_fs"); add("P8", "На M1 пробой при всплеске ATR чаще ложный", "P(ход ещё на W/2 раньше возврата | пробой канала 20) ~ дециль ln(ATR5/ATR50), очищенный от времени суток", "M1", n, "верхний дециль − нижний, п.п.", *e, u, "меньше издержек; полезно как запрет входа по импульсу на M1", "на M10, H1, D1 не наблюдается", "подтверждена статистически", 4, 2, 1, 4, 3, 2, 5)
    e, u, n = from_ev("trend_cont|M1", "dist_atr"); add("P9", "На M1 быстрый тренд ломается чаще медленного", "P(+θ/2 раньше −θ/2 | внутри тренда DC) ~ дециль |C[t]−C[t−20]|/ATR14", "M1", n, "верхний дециль − нижний, п.п.", *e, u, "меньше издержек", "тот же микроразворот, что P7", "подтверждена статистически", 4, 2, 1, 4, 3, 1, 5)
    e, u = from_ic("H1", "dir_eff", "er", 20, ca, "b"); add("P10", "После эффективного хода следующий ход менее эффективен", "slope( ER[t+1…t+20] ~ перцентиль |C[t]−C[t−20]|/ΣTR )", "H1, M10", N("H1"), "наклон, единицы ER (среднее ER ≈ 0,25)", *e, u, "не проверялась как самостоятельная торговля", "величина ≈ 10% среднего ER; базовый ADX14 не слабее", "подтверждена", 4, 2, 1, 5, 3, 2, 5)
    x = {k: en.loc[("H4", "sizing", "LS", k)] for k in ("base", "stress")}; add("P11", "Пробой канала на H4 приносит прибыль после издержек, но ATR в ней не нужен", "вход: C > max H[−N…−1]; выход: трейлинг k·ATR; N 20–100, k 3–8; среднее всех конфигураций", "H4 (H1 — слабее)", "месяцев 120 / 12 / 12", "Шарп ансамбля, base", f"{x['base']['is']:.2f}", f"{x['base'].oos:.2f}", f"{x['base'].ctrl:.2f}", "TTF и COFFEE вместе " + f"{x['base'].transfer:.2f}; NG и UCNY после 2025 — минус", f"весь период {x['base']['all']:.2f} [{x['base'].lo:.2f}; {x['base'].hi:.2f}], stress {x['stress']['all']:.2f}, без 6 лучших месяцев {x['base'].sr_wo_best6:.2f}; z против зеркала {mz.loc[('H4', 'sizing', 'is')].z:.1f} на IS и {mz.loc[('H4', 'sizing', 'post')].z:.1f} после", "отдельные победители сетки не проходят DSR; PBO внутри класса на H4 0,34–0,74: выбирать «лучшую» точку нельзя", "сильный кандидат, не доказанное преимущество", 3, 2, 4, 4, 3, 4, 3)
    add("P12", "Множитель трейлинга имеет плато 1,5–6 ATR, ниже 1 ATR — убыток на H1", "Шарп( N, k, период ATR )", "H1, H4", "104 + 104 точек сетки на ТФ", "см. карту параметров", "плато", "плато", "плато", "портфель 6", "настройка периода ATR (2–250) не меняет результат", "оптимум внутри плато случаен", "подтверждена", 4, 2, 3, 4, 4, 5, 5)
    z = lambda w: mz.loc[("H4", "meanrev", w)]; b = lambda t, s: en.loc[(t, "meanrev", "LS", "base")][s]
    add("P13", "Возврат к средней от границ k·ATR проигрывает на M15–H4 ещё до издержек", "вход против хода при |C−SMA| > k·ATR14, k 1,5–5", "H1, H4", "месяцев 120 / 12 / 12", "Шарп ансамбля H1 / H4, base", *[f"{b('H1', w):.2f} / {b('H4', w):.2f}" for w in ("is", "oos", "ctrl")], "портфель 6", f"z против зеркала на H4: {z('is').z:.1f} (IS), {z('post').z:.1f} (OOS+CTRL)", "обратная сторона P11: те же тренды", "подтверждена (отрицательное знание)", 5, 3, 0, 5, 4, 5, 5)
    r = ab.loc[("H1", "meanrev", "filt", "fs<:1.0")]; r = r.iloc[0] if isinstance(r, pd.DataFrame) else r
    add("P14", "Возврат к средней менее убыточен, когда ATR не растёт", "тот же вход при ATR5/ATR50 < 1", "H1", "36 пар конфигураций", "прирост средней сделки, σ20 (t)", f"{r.d_trade_is:+.3f} (t={r.t_is:.1f})", f"{r.d_trade_post:+.3f} (t={r.t_post:.1f}), OOS+CTRL", "вместе с OOS", "портфель 6", "убыток меньше, но остаётся убытком", "на H4 незначим", "устойчива, бесполезна сама по себе", 3, 2, 2, 4, 3, 2, 4)
    P = pd.DataFrame(rows).sort_values("балл", ascending=False).reset_index(drop=True); P.insert(0, "ранг", P.index + 1)

    tr = lambda tf, v: ab.loc[(tf, "trend", "filt", v)]; T = lambda r: f"{float(np.squeeze(r.t_is)):+.1f} / {float(np.squeeze(r.t_post)):+.1f}"; dirn = ca.reset_index(); d_ = dirn[(dirn.target == "dir") & (dirn.group == "ATR")]; hd = dirn[(dirn.target == "cont") & (dirn.group == "ATR") & dirn.tf.isin(["H1", "D1"])]
    auc = lambda g, w, c="auc_atr": ml[(ml.model == "gbm") & (ml.goal == g) & (ml.tf == "H1") & (ml.win == w)][c].iloc[0]; br = ev.reset_index(); br = br[br.kind.isin(["break20", "break50", "break100"]) & br.tf.isin(["M10", "H1", "D1"])]
    sq = ab.loc[("H4", "squeeze", "pct", "5")]
    neg = [
        ("N1", "ATR предсказывает направление цены", f"{len(d_)} проверок наклона, причинные перцентили", f"подтверждено {int(d_.confirmed.sum())}: наклон ≤0,02 ATR·√h (дивергенция цены и ATR на M10)", "опровергнута практически полностью"),
        ("N2", "Рост ATR подтверждает продолжение тренда на H1 и D1", f"{len(hd)} проверок", f"подтверждено {int(hd.confirmed.sum())}; фильтр ATR5/ATR50 > 1,2 к EMA: t IS/после на H1 {T(tr('H1', 'fs>:1.2'))}, на H4 {T(tr('H4', 'fs>:1.2'))}", "опровергнута"),
        ("N3", "Сжатие ATR повышает долю истинных пробоев", f"{len(br)} проверок на M10, H1, D1", f"подтверждено {int(br.confirmed.sum())}; фильтр «перцентиль < 5%» к пробою на H4: t {T(sq)}", "опровергнута"),
        ("N4", "Кульминация ATR и растяжение дают торгуемый разворот", "216 конфигураций × 4 ТФ × 3 стороны", f"Шарп ансамбля H1 {en.loc[('H1', 'exhaust', 'LS', 'base')]['is']:.2f} / после {en.loc[('H1', 'exhaust', 'LS', 'base')].post:.2f}; H4 {en.loc[('H4', 'exhaust', 'LS', 'base')]['is']:.2f} / {en.loc[('H4', 'exhaust', 'LS', 'base')].post:.2f}", "опровергнута"),
        ("N5", "Торговля против ложного пробоя с ATR-фильтром", "270 конфигураций × 4 ТФ × 3 стороны", f"Шарп H1 {en.loc[('H1', 'falsebrk', 'LS', 'base')]['is']:.2f} / {en.loc[('H1', 'falsebrk', 'LS', 'base')].post:.2f}; H4 {en.loc[('H4', 'falsebrk', 'LS', 'base')]['is']:.2f} / {en.loc[('H4', 'falsebrk', 'LS', 'base')].post:.2f}", "опровергнута"),
        ("N6", "Режим «тренд/флет» можно предсказать по ATR", "бустинг и логистическая регрессия, purged CV", f"AUC H1 только ATR: тренд {auc('trend', 'oos'):.2f} OOS, {auc('trend', 'ctrl'):.2f} CTRL; флет {auc('flat', 'oos'):.2f}, {auc('flat', 'ctrl'):.2f}", "опровергнута на H1, H4, D1; на M10 AUC до 0,60 без торговой ценности"),
        ("N7", "Переключение тренд/возврат по модели режимов улучшает результат", "ежегодное переобучение, 100 случайных сдвигов гейта", "; ".join(f"{t}: Шарп {ad.loc[(t, 'always')].sr_all:.2f} без переключения → {ad.loc[(t, 'model')].sr_all:.2f} с моделью, p={ad.loc[(t, 'model')].p_gate:.2f}" for t in ("H1", "H4")), "опровергнута"),
        ("N8", "ATR-выход лучше постоянного той же средней дистанции", "72 пары конфигураций", f"t H1 {T(ab.loc[('H1', 'exits', 'mode', 'atr')])}, H4 {T(ab.loc[('H4', 'exits', 'mode', 'atr')])}, M15 {T(ab.loc[('M15', 'exits', 'mode', 'atr')])}", "не подтверждена на H1 и H4; на M15 улучшает убыточную систему"),
        ("N9", "Размер ~1/ATR повышает доходность на риск", "18 пар конфигураций", f"t H1 {T(ab.loc[('H1', 'sizing', 'size', 'atr14')])}, H4 {T(ab.loc[('H4', 'sizing', 'size', 'atr14')])}; обычная RV20 — {T(ab.loc[('H4', 'sizing', 'size', 'rv20')])}", "не подтверждена"),
        ("N10", "Скрытые состояния ATR (HMM, k-средних) различают трендовость", "3 состояния, 5 кластеров", "ER и P(продолжения) одинаковы в пределах ошибки; различается только волатильность", "опровергнута"),
        ("N11", "Существует оптимальный период или сглаживание ATR", "2 149 сочетаний периода, окна и сглаживания", "широкое плато; при равном периоде IC у SMA и WMA ниже на 0,01–0,03 — их память короче, у Wilder самая длинная", "опровергнута: важна длина памяти, а не формула"),
        ("N12", "Стратегии с ATR прибыльны на M5 и M15", "2 613 конфигураций × 3 стороны на каждом ТФ", f"SPA p на IS: M5 {json.loads((R / 'strategy_meta.json').read_text())['M5']['spa_is']:.2f}, M15 {json.loads((R / 'strategy_meta.json').read_text())['M15']['spa_is']:.2f}", "опровергнута после издержек"),
        ("N13", "Продолжение хода на H1 и D1 слабее при высоком ATR (внутримесячный IC до −0,06)", "повторная причинная проверка", "с порогами, известными заранее, эффект исчезает: IC сравнивал ATR со средним ещё не закончившегося месяца", "артефакт метода, исключена"),
        ("N14", "Флет «созревает»: чем дольше длится, тем вероятнее пробой", "выживаемость серий |ER20| против зеркала", "M10–D1: риск окончания как на зеркальном рынке; на M1 длинные флеты, наоборот, затягиваются", "опровергнута")]
    Q = pd.DataFrame(neg, columns=["id", "гипотеза", "проверка", "результат", "вердикт"]); P.to_csv(R / "catalog.csv", index=False); Q.to_csv(R / "catalog_rejected.csv", index=False); return P, Q


if __name__ == "__main__":
    p, q = build(); pd.set_option("display.width", 250, "display.max_colwidth", 95); print(p[["ранг", "id", "закономерность", "выборка", "IS", "OOS", "CTRL", "инструменты", "балл"]].to_string()); print(p[["id", "смысл"]].to_string()); print(q.to_string())
