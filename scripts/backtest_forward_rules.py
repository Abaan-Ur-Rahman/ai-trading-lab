"""Historical consistency check of the four forward-test rules (A-D).

Why this exists: rule D (24-bar hold) passed the forward test, 2026-10-01 to
2026-12-05, but on only 29 trades and as the best of four candidates. This
asks a second, independent question: does D also hold up on the 17 months
BEFORE the forward test, with exactly the same walk-forward setup as
backtest_walk_forward.py (dollar-feature model, retrained monthly on past
data only, 5 seeds, 0.05% cost per side)?

D was defined on 2026-10-06 from first principles (larger moves relative to
costs), not tuned on this period, so this period is fair evidence. It is
read-only: it changes no rule, model or data, and writes one report file.

How to read it: if D is also positive here (all bars and weekday-only), the
forward pass is less likely to be luck. If D loses here, the forward pass
was most likely a favourable two months, and D should not go further.

Usage:
    python scripts/backtest_forward_rules.py
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import numpy as np
import pandas as pd

from backtest.engine import buy_and_hold, run_backtest
from backtest_walk_forward import (
    HORIZON,
    PRIMARY_CSV,
    SECONDARY_CSVS,
    START,
    THRESHOLD,
    walk_forward_signals,
)
from features.pipeline import build_feature_dataset
from forward.tracking import weekday_tradeable_signals
from forward_test import RULES
from ml.dataset import FEATURE_COLUMNS
from walk_forward_sweep import build_combined_dataset, load_ohlcv

OUTPUT = PROJECT_ROOT / "reports" / "backtest_forward_rules.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()

    primary = load_ohlcv(PRIMARY_CSV)
    secondary_frames = {name: load_ohlcv(path) for name, path in SECONDARY_CSVS.items()}
    base_ds = build_feature_dataset(primary, horizon=HORIZON, threshold=THRESHOLD)
    combined_ds, cross_columns = build_combined_dataset(base_ds, primary, secondary_frames)
    common = base_ds.index.intersection(combined_ds.index).sort_values()
    dataset, columns = combined_ds.loc[common], FEATURE_COLUMNS + cross_columns
    start_position = int(common.searchsorted(pd.Timestamp(START, tz="UTC")))
    print(f"Period {common[start_position]:%Y-%m-%d} to {common[-1]:%Y-%m-%d}, "
          f"dollar-feature model, {args.seeds} seeds. Rules exactly as in scripts/forward_test.py.")

    # One set of walk-forward signals per seed, shared by all four rules.
    signal_sets = []
    for seed in range(args.seeds):
        signal_sets.append(walk_forward_signals(dataset, columns, start_position, seed, args.jobs))
        print(f"  signals ready for seed {seed}")

    summary = {}
    for name, config in RULES.items():
        runs, weekday_runs = [], []
        for signals in signal_sets:
            runs.append(run_backtest(primary, signals, config).metrics)
            prices = primary.loc[signals.index.min():]
            weekday = weekday_tradeable_signals(signals, prices.index, config.holding_bars)
            weekday_runs.append(run_backtest(primary, weekday, config).metrics if not weekday.empty else None)
        summary[name] = {
            "rules": asdict(config),
            "total_return": [r["total_return"] for r in runs],
            "sharpe_ratio": [r["sharpe_ratio"] for r in runs],
            "max_drawdown": [r["max_drawdown"] for r in runs],
            "n_trades": [r["n_trades"] for r in runs],
            "weekday_total_return": [w["total_return"] if w else 0.0 for w in weekday_runs],
            "weekday_sharpe_ratio": [w["sharpe_ratio"] if w else 0.0 for w in weekday_runs],
        }

    last_bar = common[-1]
    benchmark = buy_and_hold(primary.loc[:last_bar], common[start_position]).metrics

    print(f"\n=== Historical walk-forward, mean over {args.seeds} seeds [min to max] ===")
    print(f"{'rule':<16}{'return':>26}{'sharpe':>10}{'max DD':>9}{'trades':>8}"
          f"{'weekday ret':>13}{'wkday shrp':>11}{'seeds +':>9}")
    for name, s in summary.items():
        ret = np.array(s["total_return"])
        positive = int(((ret > 0) & (np.array(s["weekday_total_return"]) > 0)).sum())
        print(f"{name:<16}{ret.mean():>+9.1%} [{ret.min():+.1%} to {ret.max():+.1%}]"
              f"{np.mean(s['sharpe_ratio']):>+10.2f}{np.mean(s['max_drawdown']):>9.1%}"
              f"{np.mean(s['n_trades']):>8.0f}{np.mean(s['weekday_total_return']):>+13.1%}"
              f"{np.mean(s['weekday_sharpe_ratio']):>+11.2f}{f'{positive}/{args.seeds}':>9}")
    print(f"{'buy_and_hold':<16}{benchmark['total_return']:>+9.1%}{'':>17}{benchmark['sharpe_ratio']:>+10.2f}"
          f"{benchmark['max_drawdown']:>9.1%}")
    print("\n'seeds +' = seeds where the rule made money on all bars AND on weekday-only trades.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({
        "period": [str(common[start_position]), str(last_bar)],
        "seeds": args.seeds,
        "rules": summary,
        "buy_and_hold": benchmark,
    }, indent=2, default=str))
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
