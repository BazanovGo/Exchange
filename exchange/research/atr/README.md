# ATR: волатильность и рыночные режимы

Восемь фьючерсов MOEX (BR, NG, GOLD, Si, MXI, UCNY, TTF, COFFEE), минутные данные 2015–2026.

* **Отчёт:** [`notebooks/04_atr_research.ipynb`](../../notebooks/04_atr_research.ipynb)
* **Интерактивный дашборд:** `results/dashboard.html` — скачать и открыть в браузере (GitHub HTML не исполняет)
* **Протокол и отступления от него:** [`PROTOCOL.md`](PROTOCOL.md)
* **Каталог:** `results/catalog.csv` и `results/catalog_rejected.csv`

**Вывод.** ATR предсказывает масштаб движения, но не направление, не тренд и не истинность пробоя. Пробойные системы на H4
положительны после издержек за счёт трендов, а не ATR; строгий критерий торгового преимущества (DSR) не выполнен.

## Воспроизведение

Python 3.12 с `numpy pandas<3 pyarrow numba scipy scikit-learn lightgbm hmmlearn ruptures shap matplotlib nbformat nbclient
ipykernel jinja2 pytest`. Котировки и промежуточные файлы лежат вне git: `ATR_QUOTES` (по умолчанию `quotes/`) и `ATR_WORK`
(`work/`, около 3 ГБ). `NPROC` ограничивает число процессов.

| Шаг | Команда | Что даёт |
|---|---|---|
| 1 | `python fetch_quotes.py` | котировки релиза AlfaNadzor `quotes-2026-12-15`, сверка SHA-256 |
| 2 | `python audit.py` | склейка контрактов, `data_audit.csv` |
| 3 | `python stats.py` → `stats.py nulls D1,H1,M10,M1` → `stats.py collect` | ранговые IC, условные распределения, достижение уровней |
| 4 | `python causal.py D1,H1,M10,M1` → `causal.py collect` | причинная проверка направления, `causal_tests.csv` |
| 5 | `python events.py D1,H1,M10,M1` → `events.py mirror D1,H1,M10,M1 2` → `events_analyze.py` | тренды, откаты, пробои, флеты против зеркала |
| 6 | `python regimes.py`; `ml.py D1`, `ml.py H1`, `ml.py M10` | HMM, кластеры, MI, сдвиги, байес, HAR; бустинг, SHAP |
| 7 | `python params.py D1,H1,M10 all` | карты параметров |
| 8 | `python strat.py H4,H1,M15,M5` → `strat_analyze.py H4` (`H1`, `M15`, `M5`, `nulls`) | сетка стратегий, WFA, CPCV, PBO, SPA, DSR, абляция |
| 9 | `python robust_final.py`; `adaptive.py`; `dist.py`; `m10_momentum.py` | ансамбли, адаптивная модель, распределения, экономика |
| 10 | `python export.py` → `extra.py` → `catalog.py` → `dashboard.py` → `build_notebook.py` | итоговые таблицы, пробой с ATR и без него, сделочные метрики, покрытие, каталог, дашборд, ноутбук |

Проверки: `pytest test_atr.py` — причинность признаков и сигналов, формулы ATR, сохранение TR на зеркале, сверка торгового ядра с
независимой реализацией, причинность ролла, наклон `causal.py` против МНК.

Общие модули: `lib.py` (данные, признаки, нулевой рынок, статистика), `strat.py` (ядро и сетка), `figures.py` (графики),
`notebook_src.md` (текст отчёта; числа `{{…}}` подставляются из `results/`).
