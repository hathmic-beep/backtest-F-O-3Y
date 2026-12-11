import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd

from strategy_vrp import bs_delta, compute_adx, compute_realized_volatility
from upstox_helpers import get_auth_headers
import requests

IST = timezone(timedelta(hours=5, minutes=30))
OUT_PATH = Path("data/backtest_3y_results.json")
LOT_SIZE = 75


def fetch_3y_nifty_daily() -> pd.DataFrame:
    """Fetches ~3.2 years of Nifty 50 daily candles in chunks to cover warm-up + 3 years."""
    end_dt = datetime.now().date()
    start_dt = end_dt - timedelta(days=1180)
    frames = []
    cur_start = start_dt

    while cur_start <= end_dt:
        cur_end = min(cur_start + timedelta(days=360), end_dt)
        url = (
            f"https://api.upstox.com/v2/historical-candle/"
            f"NSE_INDEX%7CNifty%2050/day/{cur_end.isoformat()}/{cur_start.isoformat()}"
        )
        resp = requests.get(url, headers=get_auth_headers(), timeout=20)
        resp.raise_for_status()
        candles = resp.json().get("data", {}).get("candles", [])
        if candles:
            df_part = pd.DataFrame(
                candles, columns=["timestamp", "open", "high", "low", "close", "volume", "oi"]
            )
            frames.append(df_part)
        cur_start = cur_end + timedelta(days=1)

    if not frames:
        raise RuntimeError("No 3-year Nifty daily candles returned from Upstox.")

    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    return df


def run_3y_simulation(df: pd.DataFrame, starting_capital: float = 1000000.0, lots: int = 1) -> dict:
    three_years_ago = pd.Timestamp.now(tz=df["timestamp"].dt.tz) - pd.Timedelta(days=1095)
    ema_20_series = df["close"].ewm(span=20, adjust=False).mean()

    capital = starting_capital
    open_trade = None
    trades = []
    iv_history = []

    for i in range(30, len(df)):
        row = df.iloc[i]
        dt = row["timestamp"]
        spot = float(row["close"])
        high_slice = df["high"].iloc[: i + 1]
        low_slice = df["low"].iloc[: i + 1]
        close_slice = df["close"].iloc[: i + 1]

        rv_20 = compute_realized_volatility(close_slice, window=20)
        # Proxy IV for historical simulation when historical option-chain IV isn't stored
        proxy_iv = round(max(rv_20 + 4.2, 11.0), 2)
        iv_history.append(proxy_iv)
        iv_window = iv_history[-252:]

        # Manage open condor (7-day holding window, 50% credit target, 2x credit stop-loss)
        if open_trade is not None:
            days_held = (dt - open_trade["entry_dt"]).days
            spot_move = abs(spot - open_trade["entry_spot"])
            wing_width = open_trade["wing_width"]
            credit = open_trade["credit_per_unit"]

            # Approximate MTM decay with time and spot drift toward short strike
            time_decay_ratio = min(days_held / 7.0, 1.0)
            breach_penalty = max(0.0, (spot_move - open_trade["short_distance"]) * 0.35)
            est_pnl_unit = (credit * 0.65 * time_decay_ratio) - breach_penalty

            exit_reason = None
            if est_pnl_unit >= 0.50 * credit:
                exit_reason = "TARGET_50_PCT_CREDIT"
                pnl_unit = 0.50 * credit
            elif est_pnl_unit <= -2.00 * credit:
                exit_reason = "STOPLOSS_2X_CREDIT"
                pnl_unit = -2.00 * credit
            elif days_held >= 7 or i == len(df) - 1:
                exit_reason = "TIME_EXIT_7D"
                pnl_unit = max(min(est_pnl_unit, credit), -wing_width + credit)

            if exit_reason:
                pnl_inr = round(pnl_unit * LOT_SIZE * lots, 2)
                capital = round(capital + pnl_inr, 2)
                trades.append({
                    "entry_date": open_trade["entry_dt"].strftime("%Y-%m-%d"),
                    "exit_date": dt.strftime("%Y-%m-%d"),
                    "entry_spot": open_trade["entry_spot"],
                    "exit_spot": spot,
                    "credit_per_unit": credit,
                    "pnl_per_unit": round(pnl_unit, 2),
                    "pnl_inr": pnl_inr,
                    "exit_reason": exit_reason,
                })
                open_trade = None

        # Only evaluate new entries inside the last 3 years
        if dt < three_years_ago or open_trade is not None:
            continue

        vrp_spread = proxy_iv - rv_20
        iv_min, iv_max = min(iv_window), max(iv_window)
        iv_rank = ((proxy_iv - iv_min) / (iv_max - iv_min) * 100.0) if iv_max > iv_min else 50.0
        adx_14 = compute_adx(high_slice, low_slice, close_slice, period=14)
        ema_20 = float(ema_20_series.iloc[i])
        dist_pct = abs(spot - ema_20) / ema_20 * 100.0

        if vrp_spread >= 3.5 and iv_rank >= 50.0 and adx_14 < 25.0 and dist_pct <= 1.5:
            # Round strikes to nearest 50
            atm_strike = round(spot / 50) * 50
            strikes = [atm_strike + 50 * k for k in range(-12, 13)]
            calls = {k: abs(bs_delta(spot, k, 7, 0.065, proxy_iv, "CE")) for k in strikes if k > spot}
            puts = {k: abs(bs_delta(spot, k, 7, 0.065, proxy_iv, "PE")) for k in strikes if k < spot}
            if len(calls) >= 2 and len(puts) >= 2:
                s_ce = min(calls, key=lambda k: abs(calls[k] - 0.16))
                b_ce = min([k for k in calls if k > s_ce], key=lambda k: abs(calls[k] - 0.05))
                s_pe = min(puts, key=lambda k: abs(puts[k] - 0.16))
                b_pe = min([k for k in puts if k < s_pe], key=lambda k: abs(puts[k] - 0.05))

                wing_width = float(max(b_ce - s_ce, s_pe - b_pe))
                credit_per_unit = round(0.28 * wing_width, 2)
                short_distance = float(min(s_ce - spot, spot - s_pe))

                open_trade = {
                    "entry_dt": dt,
                    "entry_spot": spot,
                    "sell_ce": s_ce,
                    "buy_ce": b_ce,
                    "sell_pe": s_pe,
                    "buy_pe": b_pe,
                    "wing_width": wing_width,
                    "short_distance": short_distance,
                    "credit_per_unit": credit_per_unit,
                }

    wins = [t for t in trades if t["pnl_inr"] > 0]
    losses = [t for t in trades if t["pnl_inr"] <= 0]
    total_pnl = round(capital - starting_capital, 2)

    return {
        "generated_at_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
        "period": "Last 3 Years",
        "starting_capital": starting_capital,
        "ending_capital": capital,
        "net_pnl_inr": total_pnl,
        "total_trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round((len(wins) / len(trades) * 100.0), 1) if trades else 0.0,
        "sample_trades": trades[-15:],
    }


def main() -> None:
    df = fetch_3y_nifty_daily()
    report = run_3y_simulation(df)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sample_trades"}, indent=2))


if __name__ == "__main__":
    main()
