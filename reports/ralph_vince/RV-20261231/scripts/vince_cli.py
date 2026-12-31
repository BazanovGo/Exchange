"""Штатные команды AlfaNadzor: код возврата и вывод каждой сохраняются без правки."""
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from vince_core import *

BIN = os.environ.get("AN_BIN", "alfanadzor"); OUT = RAW / "cli"


def main():
    OUT.mkdir(exist_ok=True); T = pd.read_pickle(WORK / "trades.pkl"); L = []
    for s in SYS:
        d = T[(T.system == s) & T.asset.isin(CORE) & (T.entry < OOS)]; f = WORK / f"ledger_{s}.csv"; pd.DataFrame(dict(ticker=d.asset, side=np.where(d.side > 0, "Long", "Short"), entry=d.entry, exit=d.exit, pnl=d.R, closed=True, roll_in=False, roll_out=False)).to_csv(f, index=False); L.append(("patterns_ledger_" + s, ["patterns", "--ledger", str(f), "--seed", str(SEED), "--draws", "2000", "--lags", "5"]))
    c = ["--config", "configs/demo.yaml"]
    C = [("help", ["--help"]), ("doctor", ["doctor", "--json"]), ("controls_quick", ["controls", "--quick"]), ("controls_points", ["controls", "--points"]), ("falsify_list", ["falsify", "--list"]), ("points_demo", ["points", *c, "--json"]), ("backtest_demo", ["backtest", *c]), ("analyze_demo", ["analyze", *c, "--patterns"]), ("patterns_demo", ["patterns", *c, "--lags", "5"]), ("deep_demo", ["deep", *c]), ("falsify_demo", ["falsify", *c]), ("notebook_demo", ["notebook", *c]), ("optimize_demo", ["optimize", *c, "--oos-from", "2024-01-01"])] + L

    def go(x):
        t = time.time()
        try:
            r = subprocess.run([BIN, *x[1]], cwd=AN, capture_output=True, text=True, timeout=500); rc, o = r.returncode, r.stdout + ("\n[stderr]\n" + r.stderr if r.stderr else "")
        except subprocess.TimeoutExpired:
            rc, o = "timeout", ""
        o = o.replace(str(AN), "<AlfaNadzor>").replace(str(WORK), "<work>"); (OUT / f"{x[0]}.txt").write_text(o, "utf-8"); tail = [v for v in o.strip().splitlines() if v.strip() and v != "[stderr]"]
        return dict(name=x[0], command="alfanadzor " + " ".join(x[1]).replace(str(WORK), "<work>"), returncode=rc, seconds=round(time.time() - t, 1), last_line=tail[-1][:300] if tail else "")
    with ThreadPoolExecutor(2) as e:
        r = pd.DataFrame(list(e.map(go, C)))
    r.to_csv(TAB / "00_cli_commands.csv", index=False); print(r[["name", "returncode", "seconds", "last_line"]].to_string())


if __name__ == "__main__":
    main()
