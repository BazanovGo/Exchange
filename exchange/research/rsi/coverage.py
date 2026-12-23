"""Отчёт о покрытии (раздел 40 ТЗ): по каждому эксперименту — сколько систем возможно, сколько проверено, что исключено и почему."""
import causal  # noqa: F401
import json

import numpy as np
import pandas as pd

import maps
import surf
from osc import RES, WORK, lib

FULL = 249 * 99 * 99


def main():
    L = pd.DataFrame([json.loads(x) for x in open(WORK / "log.jsonl")]).drop_duplicates(["tf", "spec", "seed"], keep="last"); rows = []
    def add(name, theory, tested, sec, why="", status="завершён", space=""):
        rows.append(dict(experiment=name, space=space, theoretical=theory, tested=tested, excluded=theory - tested, coverage_pct=100 * tested / theory if theory else 0, seconds=sec, systems_per_s=tested / sec if sec else np.nan, why_excluded=why, status=status))
    S = L[~L.spec.str.startswith("pairs")]; R = S[S.seed.isna()]
    r = R[R.spec == "rma"]; k = len(r); add("RSI Уайлдера: n × U × L × механика, портфель", 4 * FULL * 256, k * FULL * 150 + k * FULL * 106, r.sec.sum(), space=f"n 2–250, U и L 1–99 независимо, 256 назначений событий, ТФ: {', '.join(r.tf)}", why="", status="завершён" if k == 4 else "частично") if k else None
    if k:
        rows[-1].update(why_excluded="ничего: 150 механик посчитаны прямо, 106 — тождественные копии (перестановка U↔L, постоянная позиция, пустые)")
        add("То же по 8 инструментам, 8 канонических механик", 4 * 8 * 8 * FULL, k * 8 * 8 * FULL, np.nan, status="завершён" if k == 4 else "частично", space="поверхности на каждый инструмент")
    v = R[R.spec != "rma"]; nv = 23; add("Сглаживания, источники, перцентиль, StochRSI", 4 * nv * 256 * FULL, len(v) * 8 * FULL, v.sec.sum(), "8 канонических механик из 256; M5 и M15 не считались (время)", "частично", "7 сглаживаний, 8 источников, перцентиль 3 окна, EMA от RSI 3, StochRSI 2")
    m = S[S.seed.notna()]; add("Зеркальные рынки (нулевое распределение)", len(m) * 8 * FULL, len(m) * 8 * FULL, m.sec.sum(), space=", ".join(f"{t}: {int(c)}" for t, c in m.tf.value_counts().items()))
    p = L[L.spec.str.startswith("pairs")]; q = p[p.seed.isna()]; add("Пары периодов: два RSI, RSI и средняя, скорость, раздельные AG/AL", 4 * 5 * 2 * 249 ** 2, len(q) * 2 * 249 ** 2, q.sec.sum(), "M5 не считался; на M15 — три пары из пяти", "частично", "249 × 249 × 2 направления")
    x = pd.concat([pd.read_parquet(f) for f in WORK.glob("exits_*.parquet")]) if list(WORK.glob("exits_*.parquet")) else pd.DataFrame(columns=["tf", "group"]).astype(str); nt = x.tf.nunique()
    for g, n, s in (("sltp", 41 * 41, "SL и TP: нет и 0,25–10 ATR"), ("hold", 250, "удержание 1–250"), ("cd", 441, "подтверждение × задержка 0–20"), ("trail", 40, "трейлинг 0,25–10 ATR"), ("rsix", 594, "выход по уровню RSI 1–99, 3 периода")):
        e = 2 if g == "rsix" else 8; add(f"Выходы: {s}", 4 * e * n, nt * e * n, np.nan, "M5 не считался" + (", M15 не завершён" if nt < 3 else ""), "частично", f"{e} видов входа")
    add("Пересечения каждого уровня: n × 99 × 2 × горизонт", 249 * 99 * 2 * 9 * 4, sum(len(maps.XP[t]) * 99 * 2 * (7 if t == "D1" else 9) for t in maps.XP), np.nan, "M1: 12 периодов, M10: 73 периода; на D1 нет горизонтов 100 и 250 (мало истории)", "частично", "M1, M10, H1, D1")
    add("Значения RSI 0–100 × горизонт 1–250", 249 * 101 * 250 * 4, 8 * 101 * 250 * 4, np.nan, "8 периодов из 249", "частично")
    dv = [t for t in ("M10", "H1", "H4", "D1") if (WORK / f"div_{t}_14.npz").exists()]; add("Дивергенции: окна × расстояние × ΔRSI × Δцены × класс × горизонт", 18000 * 4 * 9 * 4, sum(18000 * 4 * (7 if t == "D1" else 9) for t in dv), np.nan, "период RSI только 14", "завершён" if len(dv) == 4 else "частично", "полная заявленная сетка порогов — в PROTOCOL/diverg.py")
    add("Декартово произведение всех пространств ТЗ", 1e20, 0, np.nan, "невычислимо: больше 10²⁰ систем; заменено отдельными полными экспериментами выше", "не выполняется")
    for n, w in (("Фьючерсы на акции первого эшелона", "нет в источнике котировок"), ("Наклон 2–100 и нормализация 10–500 полной сеткой с U × L", "проверены как признаки и на окнах 100, 250, 500"), ("Удержание × SL × TP × U × L совместно", "объём > 10¹²; каждая ось проверена при фиксированных входах"), ("M5: варианты осциллятора, выходы, пары", "время счёта"), ("PELT и байесовские точки смены режимов на ряде RSI", "не выполнено; режимы проверены HMM и марковскими цепями"), ("Поверхность U × L отдельно для каждой волатильности и сессии", "не выполнено")):
        rows.append(dict(experiment=n, space="", theoretical=np.nan, tested=0, excluded=np.nan, coverage_pct=0, seconds=np.nan, systems_per_s=np.nan, why_excluded=w, status="не выполнено"))
    d = pd.DataFrame(rows); d.to_csv(RES / "coverage.csv", index=False, float_format="%.6g"); print(d[["experiment", "theoretical", "tested", "coverage_pct", "seconds", "status"]].to_string())


if __name__ == "__main__":
    main()
