"""Журнал сделок пары EMA 20/80 на H4 для людей: по рынку — график с номерами, таблица и CSV. Папка — аргумент."""
import io
import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

import ma_plots as F

DIG = {"BR": 2, "NG": 3, "GOLD": 1, "Si": 0, "MXI": 1, "UCNY": 3}
HEAD = "№,вход,выход,сторона,цена входа,цена выхода,баров H4,\"результат после издержек, % цены входа\",\"лучший ход, мес. волатильностей\",\"худший ход, мес. волатильностей\",закрыта по концу данных"


def num(v, k=1, sign=False):
    v = round(float(v), k) + 0.0
    return f"{v:{'+' if sign and v else ''}.{k}f}".replace("-", "−").replace(".", ",")


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); d = F.deals(); R = []
    for t in DIG:
        z = d[d.inst == t].reset_index(drop=True); k = DIG[t]; b = io.BytesIO(); F.fig_all_deals(t).savefig(b, dpi=105); Image.open(b).convert("RGB").quantize(128, dither=Image.Dither.NONE).save(out / f"{t}.png", optimize=True)
        L = [f"# {t}: все сделки EMA 20/80 на H4", "", f"[К списку рынков](README.md) · [Скачать CSV]({t}.csv)", "", f"![Сделки {t} на графике]({t}.png)", "", "Номер на графике совпадает с номером в таблице.", "", "| № | Сторона | Вход | Цена | Выход | Цена | Итог, % |", "|---|---|---|---|---|---|---|"]; C = [HEAD]
        for i, r in enumerate(z.itertuples(), 1):
            s = "Long" if r.side > 0 else "Short"; g = num(r.net_pct, 1, True)
            L.append(f"| {i} | {s} | {r.t0:%d.%m.%Y %H:%M} | {num(r.p0, k)} | {r.t1:%d.%m.%Y %H:%M}{' *' if r.open else ''} | {num(r.p1, k)} | {'**' + g + '**' if r.net_pct > 0 else g} |"); C.append(f"{i},{r.t0:%Y-%m-%d %H:%M},{r.t1:%Y-%m-%d %H:%M},{s},{r.p0:.{k}f},{r.p1:.{k}f},{int(r.bars)},{r.net_pct:.2f},{r.mfe:.2f},{r.mae:.2f},{'да' if r.open else 'нет'}")
        L += ["", "Жирным — прибыльные сделки. Итог — после издержек, в процентах от цены входа.", "", "\\* Закрыта условно, по концу данных."]
        (out / f"{t}.md").write_text("\n".join(L) + "\n", encoding="utf-8"); (out / f"{t}.csv").write_text("\n".join(C) + "\n", encoding="utf-8")
        R.append(f"| {t} | {len(z)} | {(z.net_pct > 0).sum()} | {num(z.net_pct.max(), 1, True)} | {num(z.net_pct.min(), 1, True)} | {num(z.net_pct.sum(), 0, True)} | {num(z[z.t0 >= '2025'].net_pct.sum(), 0, True)} | {z.t0.iloc[0]:%d.%m.%Y} | [график и таблица]({t}.md) · [CSV]({t}.csv) |")
    (out / "README.md").write_text("\n".join([
        "# Все сделки EMA 20/80 на H4", "", "Разбор стратегии — в [MA](../../../MA/README.md). Это одна из 26 пар системы, взятая для показа: она не лучшая и отдельно не рекомендуется.", "",
        f"Всего {len(d)} сделок на шести рынках, прибыльных {(d.net_pct > 0).sum()}. Период — с начала торгов каждого рынка в данных до 15.12.2026.", "",
        "| Рынок | Сделок | В плюсе | Лучшая, % | Худшая, % | Сумма, % | Из неё с 2025, % | Первый вход | Файлы |", "|---|---|---|---|---|---|---|---|---|", *R, "",
        "**Правило.** EMA 20 вышла из мёртвой зоны вокруг EMA 80 вверх — Long, вниз — Short. Выход — по обратному сигналу, он же открывает новую сделку. Исполнение по открытию следующей свечи.", "",
        "**Как читать проценты.** Это сумма результатов сделок в процентах от цены входа после издержек, без реинвестирования и без выравнивания риска. Сравнивать по ней рынки нельзя: NG колеблется в десять раз сильнее UCNY.", "",
        "**Цены** — по склеенному ряду, поэтому не равны биржевым, а в ранние годы сильно от них отличаются. Проценты при этом верны. Скачок при смене контракта в прибыль не входит.", "",
        "Результаты модельные. Это не инвестиционная рекомендация."]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    warnings.simplefilter("ignore"); np.seterr(all="ignore"); main(sys.argv[1])
