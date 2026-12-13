"""Strategy 2: Multi-Confirmation Trend Following (EMA + MACD + Volume + Inv-Vol Sizing)."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from quant.data.universe import get_asset_meta
from quant.indicators import atr, ema, macd, realized_volatility, rsi, sma, volume_ratio

from .base import BaseStrategy, StrategyOutput


class TrendFollowingStrategy(BaseStrategy):
    name = "trend_following"
    label = "量价共振趋势跟踪"
    description = (
        "结合 EMA 均线多头排列、MACD 红柱动量与成交量放大确认右侧主升趋势，"
        "内置「乖离率防追高」过滤脉冲高点，并在大涨超买区自动分批止盈锁利、跌破趋势缓冲带或 ATR 止损果断离场。"
    )
    recommended_pool = "stock"

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {
            "fast_ema": 10,
            "slow_ema": 26,
            "trend_ma": 20,
            "vol_ratio_min": 0.95,
            "max_entry_bias": 0.09,      # 偏离MA20超9%不追高开新仓
            "max_entry_rsi": 74.0,       # RSI>74不追高
            "take_profit_bias": 0.16,    # 偏离MA20超16%触发分批减仓锁利
            "take_profit_rsi": 78.0,     # RSI>=78触发分批止盈
            "max_positions": 4,
            "max_single_weight": 0.35,
        }

    def generate(self, market_data: Dict[str, pd.DataFrame]) -> StrategyOutput:
        dates = self.common_dates(market_data)
        symbols = list(market_data.keys())
        fast_n = int(self.params["fast_ema"])
        slow_n = int(self.params["slow_ema"])
        ma_n = int(self.params["trend_ma"])
        vol_min = float(self.params["vol_ratio_min"])
        max_bias = float(self.params["max_entry_bias"])
        max_rsi = float(self.params["max_entry_rsi"])
        tp_bias = float(self.params["take_profit_bias"])
        tp_rsi = float(self.params["take_profit_rsi"])
        max_pos = max(1, int(self.params["max_positions"]))
        max_single = float(self.params["max_single_weight"])
        if len(symbols) == 1:
            max_single = 0.95

        feats: Dict[str, pd.DataFrame] = {}
        for sym in symbols:
            df = market_data[sym].reindex(dates).ffill()
            c = df["close"]
            m = macd(c)
            f = pd.DataFrame(index=dates)
            f["close"] = c
            f["ema_fast"] = ema(c, fast_n)
            f["ema_slow"] = ema(c, slow_n)
            f["ma_trend"] = sma(c, ma_n)
            f["bias_ma"] = c / f["ma_trend"] - 1.0
            f["rsi14"] = rsi(c, 14)
            f["macd_hist"] = m["macd_hist"]
            f["vol_ratio"] = volume_ratio(df["volume"], 20)
            f["vol_20"] = realized_volatility(c, 20).clip(lower=0.08)
            f["atr14"] = atr(df, 14)
            # Trend strength score for ranking when more than max_pos signals fire
            f["strength"] = (f["ema_fast"] / f["ema_slow"] - 1.0) * 100.0 + f["macd_hist"] / c * 50.0
            feats[sym] = f

        weights = pd.DataFrame(0.0, index=dates, columns=symbols)
        reasons: Dict[pd.Timestamp, str] = {}
        # 0.0 = flat, 1.0 = full trend position, 0.5 = half position after partial take-profit
        pos_scale: Dict[str, float] = {s: 0.0 for s in symbols}
        warmup = max(slow_n, ma_n, 26) + 2

        for i, dt in enumerate(dates):
            if i < warmup:
                continue

            partial_tp_names: List[str] = []
            for sym in symbols:
                row = feats[sym].iloc[i]
                if row[["ema_fast", "ema_slow", "ma_trend", "macd_hist", "bias_ma", "rsi14"]].isna().any():
                    pos_scale[sym] = 0.0
                    continue

                not_overextended = (row["bias_ma"] <= max_bias) and (row["rsi14"] <= max_rsi)
                bull_entry = (
                    row["ema_fast"] > row["ema_slow"]
                    and row["close"] > row["ma_trend"]
                    and row["macd_hist"] > 0
                    and not_overextended
                    and (pd.isna(row["vol_ratio"]) or row["vol_ratio"] >= vol_min)
                )
                # Small 1.2% buffer below trend MA reduces false single-day shakeouts
                trend_exit = (row["close"] < row["ma_trend"] * 0.988) or (row["ema_fast"] < row["ema_slow"])
                overbought_tp = (row["bias_ma"] >= tp_bias) or (row["rsi14"] >= tp_rsi)

                if pos_scale[sym] <= 0.0 and bull_entry:
                    pos_scale[sym] = 1.0
                elif pos_scale[sym] > 0.0:
                    if trend_exit:
                        pos_scale[sym] = 0.0
                    elif pos_scale[sym] > 0.55 and overbought_tp:
                        pos_scale[sym] = 0.5
                        partial_tp_names.append(get_asset_meta(sym).name)

            qualified = [
                (sym, float(feats[sym].at[dt, "strength"]), float(feats[sym].at[dt, "vol_20"]), pos_scale[sym])
                for sym in symbols
                if pos_scale[sym] > 0.0
            ]
            qualified.sort(key=lambda x: x[1], reverse=True)
            picked = qualified[:max_pos]

            if picked:
                inv_vols = [1.0 / max(v, 0.10) for _, _, v, _ in picked]
                inv_sum = sum(inv_vols)
                for (sym, _, _, scale), iv in zip(picked, inv_vols):
                    w = min(max_single, (iv / inv_sum) * 0.95) * scale
                    weights.at[dt, sym] = w
                if partial_tp_names:
                    reasons[dt] = "高位分批止盈减半仓: " + "、".join(partial_tp_names)
                else:
                    reasons[dt] = "趋势多头持有: " + "、".join(get_asset_meta(s).name for s, _, _, _ in picked)
            else:
                reasons[dt] = "无符合防追高标准的趋势标的，空仓观望"

        diagnostics: List[Dict[str, Any]] = []
        last_dt = dates[-1]
        for sym in symbols:
            meta = get_asset_meta(sym)
            row = feats[sym].loc[last_dt]
            w = float(weights.at[last_dt, sym])
            c = float(row["close"]) if not pd.isna(row["close"]) else 0.0
            a = float(row["atr14"]) if not pd.isna(row["atr14"]) else 0.0
            trend_ok = bool(row["ema_fast"] > row["ema_slow"] and row["close"] > row["ma_trend"])
            diagnostics.append(
                {
                    "symbol": sym,
                    "name": meta.name,
                    "category": meta.category,
                    "close": round(c, 3),
                    "score": round(float(row["strength"]), 3) if not pd.isna(row["strength"]) else 0.0,
                    "trend_ok": trend_ok,
                    "target_weight": round(w, 4),
                    "stop_loss": round(c - 2.5 * a, 3) if c > 0 and a > 0 else 0.0,
                    "note": "多头趋势共振·持有" if w > 0 else ("趋势转弱·空仓" if not trend_ok else "趋势达标·仓位已满"),
                }
            )
        diagnostics.sort(key=lambda d: (d["target_weight"], d["score"]), reverse=True)
        return StrategyOutput(target_weights=weights, reasons=reasons, diagnostics=diagnostics)
