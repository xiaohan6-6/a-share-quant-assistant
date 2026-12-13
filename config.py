"""Global configuration for the A-Share Quantitative Trading Assistant."""

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CACHE_DB_PATH = DATA_DIR / "market_cache.db"
PAPER_DB_PATH = DATA_DIR / "paper_trading.db"


@dataclass(frozen=True)
class AShareCostConfig:
    """Realistic A-share transaction cost and execution rules (2024+ standard)."""

    commission_rate: float = 0.00025      # 万2.5 佣金（买卖双边）
    min_commission: float = 5.0           # 最低佣金 5 元（ETF 通常可免五，个股默认 5 元）
    etf_min_commission: float = 0.2       # ETF 常见最低佣金
    stamp_duty_rate: float = 0.0005       # 印花税 0.05%（仅卖出，2023.8起减半征收；ETF 免印花税）
    transfer_fee_rate: float = 0.00001    # 过户费 万0.1（买卖双边，沪深统一）
    slippage_rate: float = 0.001          # 默认单边滑点 0.1%
    lot_size: int = 100                   # A 股最小买入单位：100 股/份
    enable_t_plus_1: bool = True          # A 股 T+1 限制（当日买入不可当日卖出）
    enable_price_limit: bool = True       # 涨跌停限制拦截


@dataclass(frozen=True)
class RiskConfig:
    """Portfolio risk-control defaults."""

    max_single_position: float = 0.50     # 单标的最大仓位（轮动集中策略可调整）
    atr_stop_multiplier: float = 2.5      # ATR 移动止损倍数
    hard_stop_loss_pct: float = 0.08      # 单笔硬止损 8%
    portfolio_dd_reduce: float = 0.15     # 组合回撤超过 15% 时触发降仓警示


DEFAULT_INITIAL_CAPITAL = 100_000.0
DEFAULT_BENCHMARK_SYMBOL = "510300"       # 沪深300ETF 作为默认基准
DEFAULT_DEFENSIVE_SYMBOL = "511010"       # 国债ETF 作为防御避险标的
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8050
