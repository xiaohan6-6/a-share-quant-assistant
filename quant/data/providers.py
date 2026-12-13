"""Multi-source A-share daily OHLCV provider with SQLite caching and offline simulator.

Supported sources:
- 'eastmoney': Direct public Eastmoney qfq (forward-adjusted) K-line API (free, no token).
- 'tencent': Direct public Tencent qfq K-line API (backup free source).
- 'akshare': Optional AKShare library if installed by the user.
- 'demo': High-fidelity multi-regime A-share simulator for offline testing and demos.
- 'auto': Try cached live data / live APIs first, fall back cleanly to 'demo' if offline.
"""

from datetime import datetime, timedelta
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from .cache import MarketCache
from .universe import get_asset_meta, get_price_limit_pct, infer_exchange, is_etf_symbol, normalize_symbol


DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://quote.eastmoney.com/",
}


def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    required = ["open", "high", "low", "close", "volume"]
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "amount" not in df.columns:
        df["amount"] = df["close"] * df["volume"]
    else:
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=required).copy()
    df = df[df["close"] > 0]
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df["pct_chg"] = df["close"].pct_change().fillna(0.0) * 100.0
    return df[["open", "high", "low", "close", "volume", "amount", "pct_chg"]]


def fetch_eastmoney(
    symbol: str,
    start_date: str,
    end_date: str,
    timeout: float = 8.0,
) -> pd.DataFrame:
    """Fetch forward-adjusted (前复权) daily K-lines from Eastmoney public endpoint."""
    code = normalize_symbol(symbol)
    exchange = infer_exchange(code)
    market_id = "1" if exchange == "SH" else "0"
    secid = f"{market_id}.{code}"

    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    params = {
        "secid": secid,
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101",  # daily
        "fqt": "1",    # forward adjusted (前复权)
        "beg": start_date.replace("-", ""),
        "end": end_date.replace("-", ""),
        "lmt": "10000",
    }
    resp = requests.get(url, params=params, headers=DEFAULT_HEADERS, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    klines = ((payload or {}).get("data") or {}).get("klines") or []
    if not klines:
        return pd.DataFrame()

    rows = []
    for line in klines:
        parts = line.split(",")
        if len(parts) < 7:
            continue
        rows.append(
            {
                "date": pd.to_datetime(parts[0]),
                "open": float(parts[1]),
                "close": float(parts[2]),
                "high": float(parts[3]),
                "low": float(parts[4]),
                "volume": float(parts[5]),
                "amount": float(parts[6]),
            }
        )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).set_index("date")
    return _clean_ohlcv(df)


def fetch_tencent(
    symbol: str,
    start_date: str,
    end_date: str,
    timeout: float = 8.0,
) -> pd.DataFrame:
    """Fetch forward-adjusted daily K-lines from Tencent Finance public endpoint."""
    code = normalize_symbol(symbol)
    prefix = "sh" if infer_exchange(code) == "SH" else "sz"
    full_code = f"{prefix}{code}"
    url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
    params = {
        "_var": "kline_dayqfq",
        "param": f"{full_code},day,{start_date},{end_date},2000,qfq",
    }
    resp = requests.get(url, params=params, headers=DEFAULT_HEADERS, timeout=timeout)
    resp.raise_for_status()
    text = resp.text
    if "=" in text:
        text = text.split("=", 1)[1]
    import json

    payload = json.loads(text)
    node = ((payload or {}).get("data") or {}).get(full_code) or {}
    bars = node.get("qfqday") or node.get("day") or []
    if not bars:
        return pd.DataFrame()

    rows = []
    for item in bars:
        if len(item) < 6:
            continue
        rows.append(
            {
                "date": pd.to_datetime(item[0]),
                "open": float(item[1]),
                "close": float(item[2]),
                "high": float(item[3]),
                "low": float(item[4]),
                "volume": float(item[5]),
                "amount": float(item[2]) * float(item[5]) * 100.0,
            }
        )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).set_index("date")
    return _clean_ohlcv(df)


def fetch_akshare(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Optional AKShare fetcher (used automatically if akshare is installed)."""
    import akshare as ak  # type: ignore

    code = normalize_symbol(symbol)
    s_date = start_date.replace("-", "")
    e_date = end_date.replace("-", "")
    if is_etf_symbol(code):
        raw = ak.fund_etf_hist_em(
            symbol=code, period="daily", start_date=s_date, end_date=e_date, adjust="qfq"
        )
    else:
        raw = ak.stock_zh_a_hist(
            symbol=code, period="daily", start_date=s_date, end_date=e_date, adjust="qfq"
        )
    if raw is None or raw.empty:
        return pd.DataFrame()
    rename_map = {
        "日期": "date",
        "开盘": "open",
        "收盘": "close",
        "最高": "high",
        "最低": "low",
        "成交量": "volume",
        "成交额": "amount",
    }
    raw = raw.rename(columns=rename_map)
    raw["date"] = pd.to_datetime(raw["date"])
    df = raw.set_index("date")
    return _clean_ohlcv(df)


# Asset-specific simulation profiles so the offline demo mirrors real A-share style cycles
_SIM_PROFILES: Dict[str, Dict[str, float]] = {
    "510300": {"base": 3.85, "beta": 1.00, "vol": 0.0125, "drift": 0.04, "phase": 0.0},
    "510500": {"base": 5.60, "beta": 1.15, "vol": 0.0155, "drift": 0.05, "phase": 0.8},
    "159915": {"base": 2.10, "beta": 1.30, "vol": 0.0185, "drift": 0.06, "phase": 1.4},
    "588000": {"base": 0.95, "beta": 1.35, "vol": 0.0200, "drift": 0.07, "phase": 2.0},
    "510880": {"base": 2.95, "beta": 0.55, "vol": 0.0105, "drift": 0.09, "phase": 3.1},
    "518880": {"base": 4.80, "beta": -0.10, "vol": 0.0095, "drift": 0.11, "phase": 4.2},
    "513100": {"base": 1.35, "beta": 0.35, "vol": 0.0135, "drift": 0.12, "phase": 2.6},
    "511010": {"base": 106.0, "beta": -0.05, "vol": 0.0018, "drift": 0.032, "phase": 0.0},
    "600519": {"base": 1580.0, "beta": 0.90, "vol": 0.0165, "drift": 0.06, "phase": 0.4},
    "300750": {"base": 210.0, "beta": 1.35, "vol": 0.0230, "drift": 0.08, "phase": 1.7},
    "601318": {"base": 46.0, "beta": 1.05, "vol": 0.0170, "drift": 0.05, "phase": 0.2},
    "600036": {"base": 35.0, "beta": 0.75, "vol": 0.0145, "drift": 0.08, "phase": 2.9},
    "000858": {"base": 145.0, "beta": 1.05, "vol": 0.0190, "drift": 0.05, "phase": 0.5},
    "002594": {"base": 250.0, "beta": 1.20, "vol": 0.0220, "drift": 0.10, "phase": 1.9},
    "600900": {"base": 26.5, "beta": 0.30, "vol": 0.0095, "drift": 0.10, "phase": 3.5},
    "601899": {"base": 14.5, "beta": 0.65, "vol": 0.0210, "drift": 0.12, "phase": 4.0},
    "000333": {"base": 62.0, "beta": 0.80, "vol": 0.0160, "drift": 0.09, "phase": 2.5},
    "300059": {"base": 16.5, "beta": 1.55, "vol": 0.0270, "drift": 0.07, "phase": 1.0},
}


def generate_simulated_a_share(
    symbol: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Deterministic multi-regime A-share simulator with realistic style rotation & limits."""
    code = normalize_symbol(symbol)
    meta = get_asset_meta(code)
    limit_pct = get_price_limit_pct(code, meta.name)

    dates = pd.bdate_range(start=start_date, end=end_date)
    n = len(dates)
    if n == 0:
        return pd.DataFrame()

    # Shared market factor (A-share bull -> correction -> bear -> sideways -> bull rotation)
    mkt_rng = np.random.default_rng(20240101)
    t = np.linspace(0, 1, n)
    macro_cycle = (
        0.00055 * np.sin(2 * np.pi * 1.65 * t + 0.3)
        + 0.00035 * np.cos(2 * np.pi * 3.4 * t)
    )
    mkt_shock = mkt_rng.normal(0.0, 0.0095, size=n)
    mkt_ret = macro_cycle + mkt_shock

    profile = _SIM_PROFILES.get(code)
    if profile is None:
        seed_int = int(code) if code.isdigit() else abs(hash(code)) % 100000
        profile = {
            "base": float(15 + (seed_int % 85)),
            "beta": 0.8 + (seed_int % 7) * 0.1,
            "vol": 0.016 + (seed_int % 5) * 0.002,
            "drift": 0.06,
            "phase": (seed_int % 10) * 0.6,
        }

    seed_val = (int(code) if code.isdigit() else abs(hash(code))) % (2**31 - 1)
    rng = np.random.default_rng(seed_val + 97)

    # Style-rotation wave (creates realistic persistent leadership that rotates over 2-6 months)
    rotation_wave = (
        0.00085 * np.sin(2 * np.pi * 2.1 * t + profile["phase"])
        if code != "511010"
        else 0.0
    )
    idio_noise = rng.normal(0.0, profile["vol"] * 0.72, size=n)
    daily_drift = profile["drift"] / 242.0

    # Slight momentum persistence + volatility clustering
    raw_ret = daily_drift + profile["beta"] * mkt_ret + rotation_wave + idio_noise
    returns = np.zeros(n)
    for i in range(n):
        prev_r = returns[i - 1] if i > 0 else 0.0
        vol_boost = 1.0 + min(abs(prev_r) * 8.0, 0.5)
        r = raw_ret[i] * (0.85 + 0.15 * vol_boost) + 0.06 * prev_r
        # Enforce A-share daily price limits
        returns[i] = float(np.clip(r, -limit_pct * 0.995, limit_pct * 0.995))

    close = np.empty(n)
    open_p = np.empty(n)
    high = np.empty(n)
    low = np.empty(n)
    volume = np.empty(n)

    close[0] = profile["base"]
    open_p[0] = close[0] * (1.0 + rng.normal(0.0, 0.003))
    for i in range(1, n):
        close[i] = max(0.2, close[i - 1] * (1.0 + returns[i]))
        gap = np.clip(rng.normal(0.0, profile["vol"] * 0.32), -limit_pct * 0.7, limit_pct * 0.7)
        open_p[i] = max(0.2, close[i - 1] * (1.0 + gap))

    intraday_span = np.abs(rng.normal(0.0, profile["vol"] * 0.65, size=n)) + 0.0015
    for i in range(n):
        hi_cap = close[i - 1] * (1.0 + limit_pct) if i > 0 else close[0] * (1.0 + limit_pct)
        lo_cap = close[i - 1] * (1.0 - limit_pct) if i > 0 else close[0] * (1.0 - limit_pct)
        high[i] = min(hi_cap, max(open_p[i], close[i]) * (1.0 + intraday_span[i]))
        low[i] = max(lo_cap, min(open_p[i], close[i]) * (1.0 - intraday_span[i]))
        # Volume expands on large absolute moves and breakouts
        base_vol = 2_500_000.0 if is_etf_symbol(code) else 350_000.0
        vol_mult = 0.7 + 16.0 * abs(returns[i]) + rng.uniform(0.0, 0.5)
        volume[i] = max(10_000.0, base_vol * vol_mult)

    df = pd.DataFrame(
        {
            "open": np.round(open_p, 3 if is_etf_symbol(code) else 2),
            "high": np.round(high, 3 if is_etf_symbol(code) else 2),
            "low": np.round(low, 3 if is_etf_symbol(code) else 2),
            "close": np.round(close, 3 if is_etf_symbol(code) else 2),
            "volume": np.round(volume, 0),
            "amount": np.round(close * volume, 2),
        },
        index=dates,
    )
    df.index.name = "date"
    return _clean_ohlcv(df)


class MarketDataService:
    """High-level data loader with cache, live multi-source fallback, and demo simulator."""

    def __init__(self, cache: Optional[MarketCache] = None) -> None:
        self.cache = cache or MarketCache()

    def get_history(
        self,
        symbol: str,
        start_date: str = "2022-01-01",
        end_date: Optional[str] = None,
        source: str = "auto",
        refresh: bool = False,
    ) -> Tuple[pd.DataFrame, str]:
        """Return (DataFrame, actual_source_used)."""
        code = normalize_symbol(symbol)
        end_str = end_date or datetime.now().strftime("%Y-%m-%d")

        if source == "demo":
            df = generate_simulated_a_share(code, start_date, end_str)
            return df, "demo"

        if source in ("auto", "live", "eastmoney", "tencent", "akshare"):
            if not refresh:
                cached = self.cache.load(code, "live", start_date, end_str)
                if not cached.empty and self._cache_is_fresh(cached, start_date, end_str):
                    return cached, "live(cache)"

            live_df, used = self._fetch_live(code, start_date, end_str, preferred=source)
            if not live_df.empty:
                self.cache.save(code, "live", live_df)
                sliced = live_df.loc[(live_df.index >= start_date) & (live_df.index <= end_str)]
                return sliced, used

            # Check if we have slightly stale cache before falling back to demo
            cached_any = self.cache.load(code, "live", start_date, end_str)
            if not cached_any.empty and len(cached_any) >= 30:
                return cached_any, "live(cache)"

            if source == "auto":
                df = generate_simulated_a_share(code, start_date, end_str)
                return df, "demo(offline-fallback)"

        return pd.DataFrame(), "unavailable"

    def get_universe_history(
        self,
        symbols: Iterable[str],
        start_date: str = "2022-01-01",
        end_date: Optional[str] = None,
        source: str = "auto",
        refresh: bool = False,
    ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
        """Batch fetch OHLCV history for a list of symbols."""
        data: Dict[str, pd.DataFrame] = {}
        sources: Dict[str, str] = {}
        for sym in symbols:
            code = normalize_symbol(sym)
            df, src = self.get_history(
                code, start_date=start_date, end_date=end_date, source=source, refresh=refresh
            )
            if not df.empty:
                data[code] = df
                sources[code] = src
        return data, sources

    @staticmethod
    def _cache_is_fresh(df: pd.DataFrame, start_date: str, end_date: str) -> bool:
        req_start = pd.Timestamp(start_date) + timedelta(days=15)
        req_end = min(pd.Timestamp(end_date), pd.Timestamp(datetime.now().strftime("%Y-%m-%d")))
        return df.index.min() <= req_start and df.index.max() >= (req_end - timedelta(days=4))

    @staticmethod
    def _fetch_live(
        code: str, start_date: str, end_date: str, preferred: str = "auto"
    ) -> Tuple[pd.DataFrame, str]:
        providers: List[Tuple[str, object]] = []
        if preferred == "akshare":
            providers = [("akshare", fetch_akshare), ("eastmoney", fetch_eastmoney), ("tencent", fetch_tencent)]
        elif preferred == "tencent":
            providers = [("tencent", fetch_tencent), ("eastmoney", fetch_eastmoney)]
        else:
            providers = [("eastmoney", fetch_eastmoney), ("tencent", fetch_tencent), ("akshare", fetch_akshare)]

        for name, fn in providers:
            try:
                df = fn(code, start_date, end_date)
                if df is not None and not df.empty:
                    return df, f"live({name})"
            except Exception:
                continue
        return pd.DataFrame(), "failed"


def fetch_history(
    symbol: str,
    start_date: str = "2022-01-01",
    end_date: Optional[str] = None,
    source: str = "auto",
    refresh: bool = False,
) -> Tuple[pd.DataFrame, str]:
    """Convenience wrapper around MarketDataService."""
    return MarketDataService().get_history(
        symbol=symbol, start_date=start_date, end_date=end_date, source=source, refresh=refresh
    )
