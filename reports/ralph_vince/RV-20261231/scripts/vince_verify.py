"""Проверка готовых файлов: открываются, сходятся между собой и с расчётом."""
import zipfile

import nbformat
from openpyxl import load_workbook
from playwright.sync_api import sync_playwright
from pypdf import PdfReader
from vince_core import *

N = ["01_Executive_Summary.pdf", "02_Full_Research_Report.pdf", "03_Interactive_Report.html", "04_Research_Notebook.ipynb", "05_Research_Results.xlsx", "06_Trades.csv", "07_Equity.csv", "08_Optimal_F.csv", "09_Monte_Carlo.parquet", "10_Stress_Tests.csv", "11_Portfolio_Weights.csv", "12_Research_Config.yaml", "13_Reproducibility.json", "14_Methodology_Coverage.md"]
ok = []


def ck(n, v, note=""):
    ok.append(bool(v)); print("OK  " if v else "СБОЙ", n, note)


def main():
    from vince_text import coverage, questions
    ck("Все файлы на месте", all((RUN / n).stat().st_size for n in N)); S = pd.read_csv(TAB / "02_statistics.csv"); T = pd.read_csv(RUN / "06_Trades.csv"); C = T[T.core]; g = C.groupby("system").R.agg(["size", "mean"]); s = S[(S.asset == "CORE") & (S.period == "ALL")].set_index("system")
    ck("Журнал сделок = статистика", (g["size"] == s.trades.reindex(g.index)).all() and np.allclose(g["mean"], s.expectancy_R.reindex(g.index), atol=1e-5), f"{len(C)} сделок ядра")
    pf = C[C.R > 0].R.sum() / -C[C.R < 0].R.sum(); ck("Profit Factor портфеля", abs(pf - s.profit_factor["PORT"]) < 1e-3, f"{pf:.4f}")
    E = pd.read_csv(RUN / "07_Equity.csv", index_col=0, parse_dates=True); r = E.equity_PORT.pct_change().fillna(E.equity_PORT.iloc[0] - 1); d = 1 - E.equity_PORT / np.maximum(E.equity_PORT.cummax(), 1); ck("Шарп и просадка из файла капитала", abs(r.mean() / r.std(ddof=0) * 252 ** .5 - s.sharpe["PORT"]) < .01 and abs(d.max() - s.maxdd["PORT"]) < 1e-3, f"{r.mean() / r.std() * 252 ** .5:.3f}, {d.max():.4f}")
    ck("Сумма вкладов шести систем = портфель", np.allclose(E[["R_" + k for k in SYS]].mean(axis=1), E.R_PORT, atol=1e-6)); w = pd.read_csv(RUN / "11_Portfolio_Weights.csv"); ck("Веса портфелей читаются", len(w) > 0); m = pd.read_parquet(RUN / "09_Monte_Carlo.parquet"); ck("Monte Carlo читается", len(m) > 1000, f"{len(m)} строк")
    tx = {n: "".join(p.extract_text() for p in PdfReader(RUN / n).pages) for n in N[:2]}; full = tx[N[1]]; ck("PDF: кириллица и 30 разделов", all(f"{k}. " in full for k in range(1, 31)) and "Инструкция по воспроизведению" in full and "\ufffd" not in full, f"{len(PdfReader(RUN / N[1]).pages)} стр."); ck("PDF: 35 графиков", all(f"График {k}." in full for k in range(1, 36)))
    key = [f"{s.sharpe['PORT']:.2f}".replace(".", ","), f"{100 * s.maxdd['PORT']:.1f}%".replace(".", ",")]; ck("Числа в обоих PDF те же, что в таблицах", all(k in t for k in key for t in tx.values()), ", ".join(key))
    nb = nbformat.read(RUN / N[3], 4); ck("Ноутбук выполнен без ошибок", all(c.execution_count and not any(o.output_type == "error" for o in c.outputs) for c in nb.cells if c.cell_type == "code"), f"{len(nb.cells)} ячеек"); wb = load_workbook(RUN / N[4], read_only=True); ck("xlsx открывается", len(wb.sheetnames) > 25 and zipfile.ZipFile(RUN / N[4]).testzip() is None, f"{len(wb.sheetnames)} листов")
    ck("22 вопроса, матрица без пустых причин", len(questions()) == 22 and coverage().notna().all().all()); f = json.load(open(TAB / "figures.json", encoding="utf-8")); ck("35 графиков с пояснениями", len(f) == 35 and all(x["note"] and (RUN / "figures" / (x["slug"] + ".png")).exists() for x in f))
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("RV_CHROMIUM") or None)
        for wd in (1280, 390):
            pg = b.new_page(viewport=dict(width=wd, height=900)); er = []; pg.on("pageerror", lambda e: er.append(str(e))); pg.goto("file://" + str(RUN / N[2])); n = pg.evaluate("async()=>{for(const d of document.querySelectorAll('.pl')){d.scrollIntoView();for(let i=0;i<60&&!d.querySelector('.main-svg');i++)await new Promise(r=>setTimeout(r,50))}return document.querySelectorAll('.pl .main-svg:first-child').length}"); ov = pg.evaluate("document.documentElement.scrollWidth-innerWidth"); ck(f"HTML {wd}px: графики рисуются, ошибок и прокрутки вбок нет", n >= 35 and not er and ov <= 1, f"{n}, вбок {ov}px {er[:1]}")
            if os.environ.get("RV_SHOT"):
                pg.evaluate("document.getElementById('g33').scrollIntoView()"); pg.wait_for_timeout(500); pg.screenshot(path=os.environ["RV_SHOT"] + f"_{wd}.png")
        b.close()
    print(f"{sum(ok)} из {len(ok)}"); raise SystemExit(not all(ok))


if __name__ == "__main__":
    main()
