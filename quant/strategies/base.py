"""Base strategy interface and shared output containers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List

import pandas as pd


@dataclass
class StrategyOutput:
    """Standardized output produced by every strategy before backtesting or daily scanning."""

    target_weights: pd.DataFrame
    reasons: Dict[pd.Timestamp, str] = field(default_factory=dict)
    diagnostics: List[Dict[str, Any]] = field(default_factory=list)


class BaseStrategy(ABC):
    name: str = "base"
    label: str = "基础策略"
    description: str = ""
    recommended_pool: str = "etf"  # "etf" or "stock"

    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        self.params = self.default_params()
        if params:
            self.params.update(params)

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {}

    @abstractmethod
    def generate(self, market_data: Dict[str, pd.DataFrame]) -> StrategyOutput:
        """Compute daily target portfolio weights (strictly using info up to Day T close)."""

    @staticmethod
    def common_dates(market_data: Dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
        all_idx = sorted({dt for df in market_data.values() for dt in df.index})
        return pd.DatetimeIndex(all_idx)
