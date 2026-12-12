import numpy as np
import pandas as pd
from scipy.stats import norm


def compute_realized_volatility(close_series: pd.Series, window: int = 20) -> float:
    """Annualized realized volatility (%) from daily spot closes."""
    returns = np.log(close_series / close_series.shift(1)).dropna()
    if len(returns) < window:
        return 0.0
    return float(returns.tail(window).std() * np.sqrt(252) * 100.0)


def bs_delta(spot: float, strike: float, dte: int, r: float, iv_pct: float, option_type: str) -> float:
    """Black-Scholes option delta for strike selection."""
    t_years = max(dte, 1) / 365.0
    sigma = max(iv_pct, 1.0) / 100.0
    d1 = (np.log(spot / strike) + (r + 0.5 * sigma ** 2) * t_years) / (sigma * np.sqrt(t_years))
    if option_type == "CE":
        return float(norm.cdf(d1))
    return float(norm.cdf(d1) - 1.0)


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    """14-period Average Directional Index (ADX) to filter out strong trends."""
    if len(close) < period + 2:
        return 50.0
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=close.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=close.index,
    )

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(period).mean().replace(0, np.nan)
    plus_di = 100.0 * plus_dm.rolling(period).mean() / atr
    minus_di = 100.0 * minus_dm.rolling(period).mean() / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.rolling(period).mean().dropna()
    return float(adx.iloc[-1]) if not adx.empty else 50.0
