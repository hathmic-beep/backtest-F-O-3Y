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
    tz = df["timestamp"].dt.tz
    now_ts = pd.Timestamp.now(tz=tz) if tz is not None else pd.Timestamp.now()
    three_years_ago = now_ts - pd.Timedelta(days=1095)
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

        if vrp_spread >= 1.5 and iv_rank >= 20.0 and adx_14 < 38.0 and dist_pct <= 4.0:
            atm_strike = round(spot / 50) * 50
            strikes = [atm_strike + 50 * k for k in range(-25, 26)]
            calls = {k: abs(bs_delta(spot, k, 5, 0.065, proxy_iv, "CE")) for k in strikes if k > spot}
            puts = {k: abs(bs_delta(spot, k, 5, 0.065, proxy_iv, "PE")) for k in strikes if k < spot}
            if len(calls) < 2 or len(puts) < 2:
                continue

            s_ce = min(calls, key=lambda k: abs(calls[k] - 0.22))
            higher_calls = [k for k in calls if k > s_ce]
            s_pe = min(puts, key=lambda k: abs(puts[k] - 0.22))
            lower_puts = [k for k in puts if k < s_pe]

            if not higher_calls or not lower_puts:
                continue

            b_ce = min(higher_calls, key=lambda k: abs(calls[k] - 0.06))
            b_pe = min(lower_puts, key=lambda k: abs(puts[k] - 0.06))

            wing_width = float(max(b_ce - s_ce, s_pe - b_pe))
            credit_per_unit = round(0.34 * wing_width, 2)
            short_distance = float(min(s_ce - spot, spot - s_pe))

            scaled_lots = int(np.clip(round(base_lots * (capital / starting_capital)), base_lots, max_lots))

            open_trade = {
                "entry_dt": dt,
                "entry_spot": spot,
                "lots": scaled_lots,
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

    trades_by_year = {}
    for t in trades:
        yr = t["entry_date"][:4]
        trades_by_year[yr] = trades_by_year.get(yr, 0) + 1

    return {
        "generated_at_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
        "period": "Last 3 Years (Aggressive Rectified)",
        "candles_loaded": int(len(df)),
        "data_start": str(df["timestamp"].iloc[0].date()),
        "data_end": str(df["timestamp"].iloc[-1].date()),
        "starting_capital": starting_capital,
        "ending_capital": capital,
        "net_pnl_inr": total_pnl,
        "max_drawdown_inr": max_drawdown_inr,
        "total_trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round((len(wins) / len(trades) * 100.0), 1) if trades else 0.0,
        "trades_by_year": trades_by_year,
        "sample_trades": trades[-15:],
        "all_trades": trades,
    }


def main() -> None:
    df = fetch_3y_nifty_daily()
    report = run_3y_simulation(df)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k not in ("sample_trades", "all_trades")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
