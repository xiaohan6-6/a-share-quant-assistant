"""Market data layer: universe definitions, local SQLite cache, and multi-source fetchers."""

from .providers import MarketDataService, fetch_history
from .universe import (
    DEFAULT_ETF_POOL,
    DEFAULT_STOCK_POOL,
    AssetMeta,
    get_asset_meta,
    get_price_limit_pct,
    infer_exchange,
    is_etf_symbol,
)

__all__ = [
    "AssetMeta",
    "DEFAULT_ETF_POOL",
    "DEFAULT_STOCK_POOL",
    "MarketDataService",
    "fetch_history",
    "get_asset_meta",
    "get_price_limit_pct",
    "infer_exchange",
    "is_etf_symbol",
]
