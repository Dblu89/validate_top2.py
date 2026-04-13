import argparse
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# =========================================================
# DATA STRUCTURES
# =========================================================
@dataclass
class Signal:
    family: str
    direction: int
    score: float
    entry_price: float
    stop_price: float
    target_price: float
    reason: str


@dataclass
class Trade:
    family: str
    entry_idx: int
    exit_idx: int
    direction: int
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    result_points: float
    result_r: float
    exit_reason: str
    reason: str


@dataclass
class Metrics:
    trades: int
    wins: int
    losses: int
    timeouts: int
    win_rate: float
    total_points: float
    total_r: float
    avg_r: float
    expectancy_r: float
    profit_factor: float
    max_dd_r: float
    avg_hold_bars: float


# =========================================================
# CSV LOADING
# =========================================================
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower().strip(): c for c in df.columns}
    rename_map = {}

    aliases = {
        "time": ["time", "datetime", "date", "timestamp"],
        "open": ["open", "abertura"],
        "high": ["high", "max", "maximum", "alta"],
        "low": ["low", "min", "minimum", "baixa"],
        "close": ["close", "fechamento"],
        "volume": ["volume", "tick_volume", "vol"],
    }

    for target, cands in aliases.items():
        for c in cands:
            if c in cols:
                rename_map[cols[c]] = target
                break

    df = df.rename(columns=rename_map)

    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV sem colunas obrigatórias: {missing}")

    if "volume" not in df.columns:
        df["volume"] = 0

    if "time" in df.columns:
        try:
            df["time"] = pd.to_datetime(df["time"])
        except Exception:
            pass

    return df.reset_index(drop=True)


def load_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV não encontrado: {path}")
    df = pd.read_csv(path)
    return normalize_columns(df)


# =========================================================
# FEATURES
# =========================================================
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["range"] = out["high"] - out["low"]
    out["body"] = (out["close"] - out["open"]).abs()
    out["body_dir"] = np.sign(out["close"] - out["open"])

    prev_close = out["close"].shift(1)
    tr = np.maximum(
        out["high"] - out["low"],
        np.maximum((out["high"] - prev_close).abs(), (out["low"] - prev_close).abs()),
    )
    out["tr"] = tr
    out["atr_14"] = out["tr"].rolling(14, min_periods=1).mean()
    out["atr_50"] = out["tr"].rolling(50, min_periods=1).mean()
    out["atr_ratio"] = (
        out["atr_14"] / out["atr_50"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(1.0)

    for span in [5, 9, 13, 21, 34, 50, 100]:
        out[f"ema_{span}"] = out["close"].ewm(span=span, adjust=False).mean()

    out["ema_21_slope"] = out["ema_21"].diff().fillna(0.0)
    out["ema_50_slope"] = out["ema_50"].diff().fillna(0.0)

    for lb in [3, 5, 8, 13, 21, 34]:
        out[f"hh_{lb}"] = out["high"].rolling(lb, min_periods=1).max().shift(1)
        out[f"ll_{lb}"] = out["low"].rolling(lb, min_periods=1).min().shift(1)

    out["vol_ma_20"] = out["volume"].rolling(20, min_periods=1).mean()
    out["recent_high_10"] = out["high"].rolling(10, min_periods=1).max().shift(1)
    out["recent_low_10"] = out["low"].rolling(10, min_periods=1).min().shift(1)

    out["swing_high_3"] = (
        (out["high"] > out["high"].shift(1)) &
        (out["high"] > out["high"].shift(-1))
    ).astype(int)

    out["swing_low_3"] = (
        (out["low"] < out["low"].shift(1)) &
        (out["low"] < out["low"].shift(-1))
    ).astype(int)

    return out


# =========================================================
# HELPERS
# =========================================================
def split_walkforward(n: int, train_pct: float = 0.60, valid_pct: float = 0.20) -> Dict[str, Tuple[int, int]]:
    train_end = int(n * train_pct)
    valid_end = int(n * (train_pct + valid_pct))
    return {
        "train": (0, train_end),
        "valid": (train_end, valid_end),
        "test": (valid_end, n),
    }


def in_session(ts, start_hour: int, end_hour: int) -> bool:
    if ts is None or pd.isna(ts):
        return True
    h = pd.Timestamp(ts).hour
    return start_hour <= h <= end_hour


def compute_metrics(trades: List[Trade]) -> Metrics:
    if not trades:
        return Metrics(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    wins = sum(1 for t in trades if t.result_r > 0)
    losses = sum(1 for t in trades if t.result_r < 0)
    timeouts = sum(1 for t in trades if t.exit_reason == "timeout")

    total_points = sum(t.result_points for t in trades)
    total_r = sum(t.result_r for t in trades)
    avg_r = total_r / len(trades)
    expectancy_r = avg_r

    gross_profit = sum(t.result_r for t in trades if t.result_r > 0)
    gross_loss = abs(sum(t.result_r for t in trades if t.result_r < 0))
    pf = gross_profit / gross_loss if gross_loss > 0 else (999.0 if gross_profit > 0 else 0.0)

    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in trades:
        equity += t.result_r
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)

    avg_hold = np.mean([t.exit_idx - t.entry_idx for t in trades])

    return Metrics(
        trades=len(trades),
        wins=wins,
        losses=losses,
        timeouts=timeouts,
        win_rate=100.0 * wins / len(trades),
        total_points=total_points,
        total_r=total_r,
        avg_r=avg_r,
        expectancy_r=expectancy_r,
        profit_factor=pf,
        max_dd_r=max_dd,
        avg_hold_bars=float(avg_hold),
    )


# =========================================================
# STRATEGY LOGIC
# =========================================================
def calc_breakout_signal(df: pd.DataFrame, i: int, p: Dict) -> Optional[Signal]:
    if i < p["bo_lookback"] + 2:
        return None

    row = df.iloc[i]
    prev = df.iloc[i - 1]
    ts = row["time"] if "time" in df.columns else None

    if p["use_session"] and not in_session(ts, p["session_start"], p["session_end"]):
        return None

    if prev["range"] < p["bo_min_range"]:
        return None
    if prev["body"] < p["bo_min_body"]:
        return None
    if prev["atr_ratio"] < p["bo_min_atr_ratio"]:
        return None

    hh = row[f"hh_{p['bo_lookback']}"]
    ll = row[f"ll_{p['bo_lookback']}"]

    ema_fast = row[f"ema_{p['ema_fast']}"]
    ema_slow = row[f"ema_{p['ema_slow']}"]
    slope_ok = abs(row["ema_21_slope"]) >= p["bo_slope_min"]

    long_break = row["close"] > hh + p["bo_buffer"]
    short_break = row["close"] < ll - p["bo_buffer"]

    if p["bo_require_trend"]:
        trend_long = ema_fast > ema_slow
        trend_short = ema_fast < ema_slow
    else:
        trend_long = trend_short = True

    if long_break and trend_long and slope_ok:
        entry = row["close"] + p["slippage"]
        stop = entry - p["bo_stop_points"]
        target = entry + p["bo_stop_points"] * p["bo_rr"]
        return Signal("breakout", 1, 1.0, entry, stop, target, "bo_long")

    if short_break and trend_short and slope_ok:
        entry = row["close"] - p["slippage"]
        stop = entry + p["bo_stop_points"]
        target = entry - p["bo_stop_points"] * p["bo_rr"]
        return Signal("breakout", -1, 1.0, entry, stop, target, "bo_short")

    return None


def calc_sweep_signal(df: pd.DataFrame, i: int, p: Dict) -> Optional[Signal]:
    if i < 12:
        return None

    row = df.iloc[i]
    ts = row["time"] if "time" in df.columns else None

    if p["use_session"] and not in_session(ts, p["session_start"], p["session_end"]):
        return None

    recent_high = row["recent_high_10"]
    recent_low = row["recent_low_10"]

    bearish_sweep = row["high"] > recent_high + p["sw_sweep_buffer"] and row["close"] < row["open"]
    bullish_sweep = row["low"] < recent_low - p["sw_sweep_buffer"] and row["close"] > row["open"]

    if bearish_sweep:
        entry = row["close"] - p["slippage"]
        stop = row["high"] + p["sw_stop_buffer"]
        risk = stop - entry
        if risk <= 0:
            return None
        target = entry - risk * p["sw_rr"]
        return Signal("sweep", -1, 1.0, entry, stop, target, "sw_short")

    if bullish_sweep:
        entry = row["close"] + p["slippage"]
        stop = row["low"] - p["sw_stop_buffer"]
        risk = entry - stop
        if risk <= 0:
            return None
        target = entry + risk * p["sw_rr"]
        return Signal("sweep", 1, 1.0, entry, stop, target, "sw_long")

    return None


def calc_smc_signal(df: pd.DataFrame, i: int, p: Dict) -> Optional[Signal]:
    if i < p["smc_bos_lookback"] + 3:
        return None

    row = df.iloc[i]
    ts = row["time"] if "time" in df.columns else None

    if p["use_session"] and not in_session(ts, p["session_start"], p["session_end"]):
        return None

    hh = row[f"hh_{p['smc_bos_lookback']}"]
    ll = row[f"ll_{p['smc_bos_lookback']}"]

    long_bos = row["close"] > hh + p["smc_bos_buffer"]
    short_bos = row["close"] < ll - p["smc_bos_buffer"]

    if long_bos:
        entry = row["close"] + p["slippage"]
        stop = entry - p["smc_stop_buffer"]
        target = entry + p["smc_stop_buffer"] * p["smc_rr"]
        return Signal("smc", 1, 1.0, entry, stop, target, "smc_long")

    if short_bos:
        entry = row["close"] - p["slippage"]
        stop = entry + p["smc_stop_buffer"]
        target = entry - p["smc_stop_buffer"] * p["smc_rr"]
        return Signal("smc", -1, 1.0, entry, stop, target, "smc_short")

    return None


def generate_signal(df: pd.DataFrame, i: int, p: Dict) -> Optional[Signal]:
    family = p["strategy_family"]
    if family == "candidate_201":
        return calc_breakout_signal(df, i, p)
    if family == "candidate_1211":
        return calc_sweep_signal(df, i, p)
    if family == "candidate_625":
        return calc_smc_signal(df, i, p)
    return None


# =========================================================
# BACKTEST
# =========================================================
def run_backtest(df: pd.DataFrame, p: Dict, start_idx: int, end_idx: int) -> List[Trade]:
    trades: List[Trade] = []
    i = max(start_idx, 60)

    while i < end_idx - 1:
        sig = generate_signal(df, i, p)
        if sig is None:
            i += 1
            continue

        entry_idx = i
        max_exit = min(end_idx - 1, i + p["global_max_hold_bars"])

        exit_price = df.iloc[max_exit]["close"]
        exit_idx = max_exit
        exit_reason = "timeout"

        for j in range(i + 1, max_exit + 1):
            row = df.iloc[j]
            if sig.direction == 1:
                if row["low"] <= sig.stop_price:
                    exit_price = sig.stop_price
                    exit_idx = j
                    exit_reason = "stop"
                    break
                if row["high"] >= sig.target_price:
                    exit_price = sig.target_price
                    exit_idx = j
                    exit_reason = "target"
                    break
            else:
                if row["high"] >= sig.stop_price:
                    exit_price = sig.stop_price
                    exit_idx = j
                    exit_reason = "stop"
                    break
                if row["low"] <= sig.target_price:
                    exit_price = sig.target_price
                    exit_idx = j
                    exit_reason = "target"
                    break

        if sig.direction == 1:
            result_points = exit_price - sig.entry_price
            risk = sig.entry_price - sig.stop_price
        else:
            result_points = sig.entry_price - exit_price
            risk = sig.stop_price - sig.entry_price

        result_r = result_points / risk if risk > 0 else 0.0

        trades.append(
            Trade(
                family=sig.family,
                entry_idx=entry_idx,
                exit_idx=exit_idx,
                direction=sig.direction,
                entry_price=sig.entry_price,
                exit_price=exit_price,
                stop_price=sig.stop_price,
                target_price=sig.target_price,
                result_points=result_points,
                result_r=result_r,
                exit_reason=exit_reason,
                reason=sig.reason,
            )
        )

        i = exit_idx + 1

    return trades


# =========================================================
# PARAMS: DUAS MELHORES
# =========================================================
def get_top2_params() -> List[Dict]:
    # candidate_201
    p1 = {
        "strategy_family": "candidate_201",
        "use_session": True,
        "session_start": 9,
        "session_end": 18,
        "ema_fast": 13,
        "ema_slow": 34,
        "slippage": 1,
        "global_max_hold_bars": 74,
        "bo_lookback": 21,
        "bo_buffer": 7,
        "bo_min_range": 5,
        "bo_min_body": 11,
        "bo_min_atr_ratio": 0.8,
        "bo_slope_min": 0.10,
        "bo_require_trend": False,
        "bo_stop_points": 58,
        "bo_rr": 1.47,
        "sw_sweep_buffer": 0.5,
        "sw_stop_buffer": 8,
        "sw_rr": 2.0,
        "smc_bos_lookback": 8,
        "smc_bos_buffer": 2,
        "smc_stop_buffer": 10,
        "smc_rr": 2.0,
    }

    # candidate_1211
    p2 = {
        "strategy_family": "candidate_1211",
        "use_session": True,
        "session_start": 10,
        "session_end": 18,
        "ema_fast": 9,
        "ema_slow": 34,
        "slippage": 2,
        "global_max_hold_bars": 37,
        "bo_lookback": 13,
        "bo_buffer": 5,
        "bo_min_range": 4,
        "bo_min_body": 8,
        "bo_min_atr_ratio": 0.5,
        "bo_slope_min": 0.05,
        "bo_require_trend": False,
        "bo_stop_points": 50,
        "bo_rr": 1.50,
        "sw_sweep_buffer": 0.8,
        "sw_stop_buffer": 7,
        "sw_rr": 3.60,
        "smc_bos_lookback": 8,
        "smc_bos_buffer": 2,
        "smc_stop_buffer": 12,
        "smc_rr": 2.0,
    }

    return [p1, p2]


# =========================================================
# PORTFOLIO
# =========================================================
def combine_trades_portfolio(trades_dict: Dict[str, List[Trade]]) -> List[Trade]:
    combined: List[Trade] = []
    for _, trades in trades_dict.items():
        combined.extend(trades)
    combined.sort(key=lambda x: x.entry_idx)
    return combined


# =========================================================
# MAIN
# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="CSV já limpo")
    parser.add_argument("--outdir", default="top2_reports", help="Pasta de saída")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    df = load_csv(args.csv)
    df = add_features(df)

    splits = split_walkforward(len(df))
    top2 = get_top2_params()

    rows = []
    trades_out = []
    portfolio_test_trades: Dict[str, List[Trade]] = {}

    for p in top2:
        train_trades = run_backtest(df, p, *splits["train"])
        valid_trades = run_backtest(df, p, *splits["valid"])
        test_trades = run_backtest(df, p, *splits["test"])

        train_m = compute_metrics(train_trades)
        valid_m = compute_metrics(valid_trades)
        test_m = compute_metrics(test_trades)

        portfolio_test_trades[p["strategy_family"]] = test_trades

        rows.append({
            "strategy": p["strategy_family"],
            "train_trades": train_m.trades,
            "train_pf": train_m.profit_factor,
            "train_total_r": train_m.total_r,
            "train_avg_r": train_m.avg_r,
            "train_win_rate": train_m.win_rate,
            "train_max_dd_r": train_m.max_dd_r,
            "valid_trades": valid_m.trades,
            "valid_pf": valid_m.profit_factor,
            "valid_total_r": valid_m.total_r,
            "valid_avg_r": valid_m.avg_r,
            "valid_win_rate": valid_m.win_rate,
            "valid_max_dd_r": valid_m.max_dd_r,
            "test_trades": test_m.trades,
            "test_pf": test_m.profit_factor,
            "test_total_r": test_m.total_r,
            "test_avg_r": test_m.avg_r,
            "test_win_rate": test_m.win_rate,
            "test_max_dd_r": test_m.max_dd_r,
        })

        for t in test_trades:
            trades_out.append({
                "strategy": p["strategy_family"],
                "entry_idx": t.entry_idx,
                "exit_idx": t.exit_idx,
                "direction": t.direction,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "result_points": t.result_points,
                "result_r": t.result_r,
                "exit_reason": t.exit_reason,
                "reason": t.reason,
            })

    individual_df = pd.DataFrame(rows)
    individual_df.to_csv(os.path.join(args.outdir, "top2_individual_report.csv"), index=False)

    trades_df = pd.DataFrame(trades_out)
    trades_df.to_csv(os.path.join(args.outdir, "top2_all_trades.csv"), index=False)

    portfolio_trades = combine_trades_portfolio(portfolio_test_trades)
    portfolio_metrics = compute_metrics(portfolio_trades)

    portfolio_df = pd.DataFrame([{
        "portfolio_name": "combined_top2",
        "portfolio_trades": portfolio_metrics.trades,
        "portfolio_win_rate": portfolio_metrics.win_rate,
        "portfolio_total_points": portfolio_metrics.total_points,
        "portfolio_total_r": portfolio_metrics.total_r,
        "portfolio_avg_r": portfolio_metrics.avg_r,
        "portfolio_pf": portfolio_metrics.profit_factor,
        "portfolio_max_dd_r": portfolio_metrics.max_dd_r,
    }])
    portfolio_df.to_csv(os.path.join(args.outdir, "top2_portfolio_report.csv"), index=False)

    print("\nRelatórios salvos em:", args.outdir)
    print("- top2_individual_report.csv")
    print("- top2_portfolio_report.csv")
    print("- top2_all_trades.csv")


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    main()