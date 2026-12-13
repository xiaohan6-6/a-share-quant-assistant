"""Technical indicators and quantitative factor calculations for A-share series."""

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    dif = ema(close, fast) - ema(close, slow)
    dea = ema(dif, signal)
    hist = (dif - dea) * 2.0
    return pd.DataFrame({"dif": dif, "dea": dea, "macd_hist": hist}, index=close.index)


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def bollinger_bands(
    close: pd.Series, window: int = 20, num_std: float = 2.0
) -> pd.DataFrame:
    mid = sma(close, window)
    std = close.rolling(window=window, min_periods=window).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    pct_b = (close - lower) / (upper - lower).replace(0.0, np.nan)
    return pd.DataFrame(
        {"boll_mid": mid, "boll_upper": upper, "boll_lower": lower, "boll_pct_b": pct_b},
        index=close.index,
    )


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()


def volume_ratio(volume: pd.Series, window: int = 20) -> pd.Series:
    avg_vol = volume.rolling(window=window, min_periods=max(5, window // 2)).mean()
    return volume / avg_vol.replace(0.0, np.nan)


def momentum_score_r2(close: pd.Series, window: int = 25) -> pd.Series:
    """Annualized log-linear slope multiplied by R^2 (quality-adjusted momentum).

    Widely used in A-share ETF momentum rotation because it rewards smooth uptrends
    and penalizes choppy spikes or V-shaped noise.
    """
    log_p = np.log(close.to_numpy(dtype=float))
    n = len(log_p)
    scores = np.full(n, np.nan, dtype=float)
    x = np.arange(window, dtype=float)
    x_mean = x.mean()
    x_var = np.sum((x - x_mean) ** 2)

    for i in range(window - 1, n):
        y = log_p[i - window + 1 : i + 1]
        if np.any(np.isnan(y)):
            continue
        y_mean = y.mean()
        cov = np.sum((x - x_mean) * (y - y_mean))
        slope = cov / x_var
        y_hat = y_mean + slope * (x - x_mean)
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - y_mean) ** 2)
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
        r2 = max(0.0, min(1.0, r2))
        annualized_return = np.expm1(slope * 250.0)
        scores[i] = annualized_return * r2

    return pd.Series(scores, index=close.index, name=f"mom_r2_{window}")


def realized_volatility(close: pd.Series, window: int = 20) -> pd.Series:
    ret = close.pct_change()
    return ret.rolling(window=window, min_periods=window).std() * np.sqrt(250.0)


def enrich_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Attach standard technical indicators to an OHLCV DataFrame without look-ahead."""
    out = df.copy()
    close = out["close"]
    out["ma5"] = sma(close, 5)
    out["ma10"] = sma(close, 10)
    out["ma20"] = sma(close, 20)
    out["ma60"] = sma(close, 60)
    out["ema12"] = ema(close, 12)
    out["ema26"] = ema(close, 26)
    macd_df = macd(close)
    out["dif"] = macd_df["dif"]
    out["dea"] = macd_df["dea"]
    out["macd_hist"] = macd_df["macd_hist"]
    out["rsi14"] = rsi(close, 14)
    out["rsi6"] = rsi(close, 6)
    boll = bollinger_bands(close, 20, 2.0)
    out["boll_mid"] = boll["boll_mid"]
    out["boll_upper"] = boll["boll_upper"]
    out["boll_lower"] = boll["boll_lower"]
    out["boll_pct_b"] = boll["boll_pct_b"]
    out["atr14"] = atr(out, 14)
    out["vol_ratio"] = volume_ratio(out["volume"], 20)
    out["mom_20"] = close.pct_change(20)
    out["mom_60"] = close.pct_change(60)
    out["mom_r2_25"] = momentum_score_r2(close, 25)
    out["vol_20"] = realized_volatility(close, 20)
    return out
