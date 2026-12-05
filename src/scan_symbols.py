"""
scan_symbols.py -- batch scanner: run strategies over many symbols with the
standard 80/20 IS/OOS split, realistic sizing + cost, strict pass filters and
a multiple-testing discount. Ranked table out, CSV saved.

    python3 scan_symbols.py --symbols AAPL,MSFT,TSLA --strategies mean_reversion,orb
    python3 scan_symbols.py --symbols QQQ,GOOGL --fetch        # fetch missing CSVs first
    python3 scan_symbols.py --symbols QQQ --fetch-only         # just download

CAVEATS: OOS is "used up" once you screen on it. Survivors are candidates for
forward paper trading, NOT proven edges. With many tests, some pass by luck.
"""
import argparse
import warnings
warnings.filterwarnings("ignore")
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_intraday import run_backtest, split_period
from data_utils import load_1min
from intraday_strategies import generate_signals_mean_reversion, generate_signals_orb

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_PATH = DATA_DIR / "scan_cache.json"
HISTORY_PATH = DATA_DIR / "scan_history.json"

STRATS = {"mean_reversion": generate_signals_mean_reversion, "orb": generate_signals_orb}


def norm_p_two_sided(t):
    return math.erfc(abs(t) / math.sqrt(2))


def load_json(p, default):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def evaluate(symbol, strat, args):
    raw = load_1min(symbol)
    df = STRATS[strat](raw.copy())
    if "session_date" not in df.columns:
        df["session_date"] = df.index.date
    n_sessions = df["session_date"].nunique()
    if n_sessions < args.min_sessions:
        return {"symbol": symbol, "strategy": strat, "status": f"too few sessions ({n_sessions})"}

    kw = dict(stop_pct=args.stop_pct, position_frac=args.position_frac, cost_pct=args.cost_bp / 1e4)
    res = {}
    for name in ("in_sample", "out_of_sample"):
        r = run_backtest(split_period(df, name, 0.8), **kw)
        res[name] = r
    full = run_backtest(df, **kw)

    oos_t = res["out_of_sample"].get("trades_df")
    n_oos = res["out_of_sample"]["num_trades"]
    t_stat = p = np.nan
    if oos_t is not None and n_oos > 2 and oos_t["pnl_pct"].std() > 0:
        t_stat = oos_t["pnl_pct"].mean() / (oos_t["pnl_pct"].std() / math.sqrt(n_oos))
        p = norm_p_two_sided(t_stat)

    pos_years = tot_years = 0
    ft = full.get("trades_df")
    if ft is not None and len(ft):
        yr = pd.to_datetime(ft["entry_time"]).dt.year
        for y, g in ft.groupby(yr):
            if len(g) >= 20:
                tot_years += 1
                pos_years += int(g["pnl_pct"].sum() > 0)

    return {
        "symbol": symbol, "strategy": strat, "status": "ok", "sessions": n_sessions,
        "is_ret": res["in_sample"]["total_return_pct"], "is_trades": res["in_sample"]["num_trades"],
        "oos_ret": res["out_of_sample"]["total_return_pct"], "oos_trades": n_oos,
        "oos_win": res["out_of_sample"]["win_rate_pct"], "oos_avg_trade_pct": res["out_of_sample"].get("avg_trade_pct", np.nan),
        "oos_maxdd": res["out_of_sample"]["max_dd_pct"],
        "t_stat": None if np.isnan(t_stat) else round(float(t_stat), 2),
        "p": None if np.isnan(p) else float(p),
        "pos_years": pos_years, "tot_years": tot_years,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", required=True)
    ap.add_argument("--strategies", default="mean_reversion,orb")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--start", default="2020-07-27")
    ap.add_argument("--end", default="2026-09-11")
    ap.add_argument("--cost-bp", type=float, default=1.0)
    ap.add_argument("--stop-pct", type=float, default=0.01)
    ap.add_argument("--position-frac", type=float, default=0.2)
    ap.add_argument("--min-oos-trades", type=int, default=150)
    ap.add_argument("--min-sessions", type=int, default=600)
    ap.add_argument("--time-budget", type=float, default=85)
    ap.add_argument("--no-reference", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore cache")
    args = ap.parse_args()

    t0 = time.time()
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    strats = [s.strip() for s in args.strategies.split(",")]

    if args.fetch or args.fetch_only:
        import subprocess, sys
        for s in symbols:
            if (DATA_DIR / f"{s}_1Min.csv").exists():
                continue
            if time.time() - t0 > args.time_budget:
                print(f"[time budget] not fetching {s}; rerun to continue")
                continue
            subprocess.run([sys.executable, "fetch_minute_data.py", "--symbols", s, "--start", args.start, "--end", args.end])
        if args.fetch_only:
            return

    cache = {} if args.fresh else load_json(CACHE_PATH, {})
    jobs = [(s, st) for s in symbols for st in strats]
    if not args.no_reference and ("MSFT", "mean_reversion") not in jobs and "mean_reversion" in strats:
        jobs.append(("MSFT", "mean_reversion"))

    rows, new_tests = [], 0
    ckey_suffix = f"|{args.cost_bp}|{args.stop_pct}|{args.position_frac}|{args.start}|{args.end}"
    for s, st in jobs:
        key = f"{s}|{st}{ckey_suffix}"
        if key in cache:
            rows.append(cache[key])
            continue
        if not (DATA_DIR / f"{s}_1Min.csv").exists():
            rows.append({"symbol": s, "strategy": st, "status": "no data"})
            continue
        if time.time() - t0 > args.time_budget:
            rows.append({"symbol": s, "strategy": st, "status": "skipped (time budget) - rerun"})
            continue
        try:
            r = evaluate(s, st, args)
        except Exception as e:
            r = {"symbol": s, "strategy": st, "status": f"error: {e}"}
        if r.get("status") == "ok":
            cache[key] = r
            new_tests += 1
            CACHE_PATH.write_text(json.dumps(cache))
        rows.append(r)

    CACHE_PATH.write_text(json.dumps(cache))
    hist = load_json(HISTORY_PATH, {"tests": 0})
    hist["tests"] += new_tests
    HISTORY_PATH.write_text(json.dumps(hist))
    total_tests = max(hist["tests"], 1)

    ok = pd.DataFrame([r for r in rows if r.get("status") == "ok"])
    bad = [r for r in rows if r.get("status") != "ok"]
    if not ok.empty:
        ok["p_adj"] = (ok["p"].astype(float) * total_tests).clip(upper=1.0)
        ok["pass_basic"] = (ok.is_ret > 0) & (ok.oos_ret > 0) & (ok.oos_trades >= args.min_oos_trades) & \
            (ok.tot_years > 0) & (ok.pos_years / ok.tot_years.replace(0, np.nan) >= 0.6)
        ok["pass_strict"] = ok.pass_basic & (ok.p_adj < 0.05)
        ok = ok.sort_values(["pass_strict", "pass_basic", "oos_ret"], ascending=False)
        cols = ["symbol", "strategy", "is_ret", "oos_ret", "oos_trades", "oos_win", "oos_avg_trade_pct", "t_stat", "p_adj", "pos_years", "tot_years", "pass_basic", "pass_strict"]
        out = DATA_DIR / f"scan_results_{datetime.now():%Y%m%d_%H%M%S}.csv"
        ok.to_csv(out, index=False)
        pd.set_option("display.width", 200)
        print(ok[cols].round(3).to_string(index=False))
        print(f"\nsaved -> {out}")
    for r in bad:
        print(f"  {r['symbol']} {r['strategy']}: {r['status']}")
    print(f"\nCumulative tests so far: {total_tests} (Bonferroni uses this). New this run: {new_tests}. Elapsed {time.time()-t0:.0f}s")
    print("Caveat: OOS is used for screening here; survivors need forward paper confirmation. Some passes are luck.")


if __name__ == "__main__":
    main()
