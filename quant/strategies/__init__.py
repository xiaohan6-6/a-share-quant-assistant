"""Strategy registry and factory helpers."""

from typing import Any, Dict, List, Type

from .base import BaseStrategy, StrategyOutput
from .etf_rotation import ETFRotationStrategy
from .mean_reversion import MeanReversionStrategy
from .multifactor import MultiFactorStrategy
from .trend_following import TrendFollowingStrategy

STRATEGY_REGISTRY: Dict[str, Type[BaseStrategy]] = {
    ETFRotationStrategy.name: ETFRotationStrategy,
    TrendFollowingStrategy.name: TrendFollowingStrategy,
    MeanReversionStrategy.name: MeanReversionStrategy,
    MultiFactorStrategy.name: MultiFactorStrategy,
}


def create_strategy(name: str, params: Dict[str, Any] | None = None) -> BaseStrategy:
    if name not in STRATEGY_REGISTRY:
        raise ValueError(f"未知策略 '{name}'，可选: {list(STRATEGY_REGISTRY.keys())}")
    return STRATEGY_REGISTRY[name](params=params)


def list_strategies() -> List[Dict[str, Any]]:
    items = []
    for cls in STRATEGY_REGISTRY.values():
        items.append(
            {
                "name": cls.name,
                "label": cls.label,
                "description": cls.description,
                "recommended_pool": cls.recommended_pool,
                "default_params": cls.default_params(),
            }
        )
    return items


__all__ = [
    "BaseStrategy",
    "ETFRotationStrategy",
    "MeanReversionStrategy",
    "MultiFactorStrategy",
    "STRATEGY_REGISTRY",
    "StrategyOutput",
    "TrendFollowingStrategy",
    "create_strategy",
    "list_strategies",
]
