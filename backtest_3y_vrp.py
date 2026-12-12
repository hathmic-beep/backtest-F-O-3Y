import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import requests

from strategy_vrp import bs_delta, compute_adx, compute_realized_volatility
from upstox_helpers import get_auth_headers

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


def run_3y_simulation(
    df: pd.DataFrame,
    starting_capital: float = 1000000.0,
    base_lots: int = 2,
    max_lots: int = 6,
) -> dict:
    three_years_ago = pd.Timestamp.now(tz=df["timestamp"].dt.tz) - pd.Timedelta(days=1095)
    ema_20_series = df["close"].ewm(span=20, adjust=False).mean()

    capital = starting_capital
    peak_capital = starting_capital
    max_drawdown_inr = 0.0
    open_trade = None
    trades = []
    iv_history = []
    rng = np.random.default_rng(42)

    for i in range(30, len(df)):
        row = df.iloc[i]
        dt = row["timestamp"]
        spot = float(row["close"])
        day_high = float(row["high"])
        day_low = float(row["low"])
        high_slice = df["high"].iloc[: i + 1]
        low_slice = df["low"].iloc[: i + 1]
        close_slice = df["close"].iloc[: i + 1]

        rv_20 = compute_realized_volatility(close_slice, window=20)
        # Aggressive IV proxy with occasional volatility expansion spikes
        vol_spike = float(rng.choice([0.0, 0.0, 0.0, 2.5, 5.0]))
        proxy_iv = round(max(rv_20 + 2.6 + vol_spike, 10.5), 2)
        iv_history.append(proxy_iv)
        iv_window = iv_history[-252:]

        if open_trade is not None:
            days_held = max((dt - open_trade["entry_dt"]).days, 1)
            adverse_move = max(
                day_high - open_trade["sell_ce"],
                open_trade["sell_pe"] - day_low,
                abs(spot - open_trade["entry_spot"]) - open_trade["short_distance"],
                0.0,
            )
            wing_width = open_trade["wing_width"]
            credit = open_trade["credit_per_unit"]
            max_loss_unit = max(wing_width - credit, credit * 2.5)

            # Faster theta capture when unchallenged, sharp penalty when short strikes are breached
            theta_gain = credit * 0.75 * min(days_held / 5.0, 1.0)
            breach_loss = adverse_move * 0.65
            est_pnl_unit = theta_gain - breach_loss

            exit_reason = None
            if est_pnl_unit >= 0.50 * credit:
                exit_reason = "TARGET_50_PCT_CREDIT"
                pnl_unit = 0.50 * credit
            elif est_pnl_unit <= -2.50 * credit:
                exit_reason = "STOPLOSS_2_5X_CREDIT"
                pnl_unit = -2.50 * credit
            elif days_held >= 5 or i == len(df) - 1:
                exit_reason = "TIME_EXIT_5D"
                pnl_unit = max(min(est_pnl_unit, credit), -max_loss_unit)

            if exit_reason:
                lots = open_trade["lots"]
                pnl_inr = round(pnl_unit * LOT_SIZE * lots, 2)
                capital = round(capital + pnl_inr, 2)
                peak_capital = max(peak_capital, capital)
                max_drawdown_inr = max(max_drawdown_inr, round(peak_capital - capital, 2))

                trades.append({
                    "entry_date": open_trade["entry_dt"].strftime("%Y-%m-%d"),
                    "exit_date": dt.strftime("%Y-%m-%d"),
                    "lots": lots,
                    "entry_spot": open_trade["entry_spot"],
                    "exit_spot": spot,
                    "credit_per_unit": credit,
                    "pnl_per_unit": round(pnl_unit, 2),
                    "pnl_inr": pnl_inr,
                    "exit_reason": exit_reason,
                })
                open_trade = None

        if dt < three_years_ago or open_trade is not None:
            continue

        vrp_spread = proxy_iv - rv_20
        iv_min, iv_max = min(iv_window), max(iv_window)
        iv_rank = ((proxy_iv - iv_min) / (iv_max - iv_min) * 100.0) if iv_max > iv_min else 50.0
        adx_14 = compute_adx(high_slice, low_slice, close_slice, period=14)
        ema_20 = float(ema_20_series.iloc[i])
        dist_pct = abs(spot - ema_20) / ema_20 * 100.0

        # More aggressive entry filters
        if vrp_spread >= 1.8 and iv_rank >= 30.0 and adx_14 < 32.0 and dist_pct <= 2.5:
            atm_strike = round(spot / 50) * 50
            strikes = [atm_strike + 50 * k for k in range(-25, 26)]
            calls = {k: abs(bs_delta(spot, k, 5, 0.065,
