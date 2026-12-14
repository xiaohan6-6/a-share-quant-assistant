"""Daily actionable Buy / Sell / Hold stock decision engine for China A-shares.

Compares the user's current holdings & cash against the latest scored A-share universe
to output an explicit next-trading-day action plan:
- SELL orders (stop-loss, trend breakdown, overbought profit-taking, or weak-rank rotation)
- HOLD list (with updated trailing stop-loss protection prices)
- BUY orders (exact 100-share lots, reference price, stop-loss, take-profit, plain-Chinese reasons)
"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import AShareCostConfig, DEFAULT_BENCHMARK_SYMBOL
from quant.catalysts import analyze_stock_catalysts, compute_catalyst_strategy_adjustment
from quant.data.providers import MarketDataService
from quant.data.universe import (
    DEFAULT_ETF_POOL,
    DEFAULT_STOCK_POOL,
    ZERO_THRESHOLD_ETF_POOL,
    get_asset_meta,
    is_etf_symbol,
    normalize_symbol,
)
from quant.engine.rules import calc_order_fee, round_lots
from quant.indicators import enrich_indicators
from quant.paper_trade import PaperTradingAccount

RISK_PROFILES: Dict[str, Dict[str, Any]] = {
    "conservative": {
        "label": "稳健保守",
        "max_exposure": 0.65,
        "osc_exposure": 0.40,
        "bear_exposure": 0.00,
        "hard_stop": 0.06,
        "atr_mult": 2.2,
        "min_buy_score": 68.0,
        "max_single_weight": 0.30,
    },
    "balanced": {
        "label": "平衡实战（推荐）",
        "max_exposure": 0.90,
        "osc_exposure": 0.60,
        "bear_exposure": 0.25,
        "hard_stop": 0.08,
        "atr_mult": 2.5,
        "min_buy_score": 62.0,
        "max_single_weight": 0.38,
    },
    "aggressive": {
        "label": "积极进攻",
        "max_exposure": 0.95,
        "osc_exposure": 0.75,
        "bear_exposure": 0.40,
        "hard_stop": 0.10,
        "atr_mult": 2.8,
        "min_buy_score": 58.0,
        "max_single_weight": 0.45,
    },
}


def _score_single_asset(symbol: str, df: pd.DataFrame) -> Dict[str, Any]:
    """Compute a 0-100 interpretable score and diagnostic signals for one A-share symbol."""
    meta = get_asset_meta(symbol)
    ind = enrich_indicators(df)
    last = ind.iloc[-1]
    prev = ind.iloc[-2] if len(ind) >= 2 else last

    close = float(last["close"])
    ma5 = float(last["ma5"]) if not pd.isna(last["ma5"]) else close
    ma20 = float(last["ma20"]) if not pd.isna(last["ma20"]) else close
    ma60 = float(last["ma60"]) if not pd.isna(last["ma60"]) else close
    ema12 = float(last["ema12"]) if not pd.isna(last["ema12"]) else close
    ema26 = float(last["ema26"]) if not pd.isna(last["ema26"]) else close
    macd_hist = float(last["macd_hist"]) if not pd.isna(last["macd_hist"]) else 0.0
    prev_macd = float(prev["macd_hist"]) if not pd.isna(prev["macd_hist"]) else 0.0
    rsi14 = float(last["rsi14"]) if not pd.isna(last["rsi14"]) else 50.0
    atr14 = float(last["atr14"]) if not pd.isna(last["atr14"]) else close * 0.025
    vol_ratio = float(last["vol_ratio"]) if not pd.isna(last["vol_ratio"]) else 1.0
    mom_r2 = float(last["mom_r2_25"]) if not pd.isna(last["mom_r2_25"]) else 0.0
    mom_20 = float(last["mom_20"]) if not pd.isna(last["mom_20"]) else 0.0
    vol_20 = float(last["vol_20"]) if not pd.isna(last["vol_20"]) else 0.28
    pct_chg = float(last["pct_chg"]) if not pd.isna(last["pct_chg"]) else 0.0
    ret_5d = float(df["close"].pct_change(5).iloc[-1] * 100.0) if len(df) > 5 else 0.0

    # Pillar 1: Medium & Short Trend Structure (0-32) — empirically validated MA60 + MA20 alignment
    trend_score = 0.0
    reasons: List[str] = []
    warnings: List[str] = []

    above_ma20 = close > ma20
    ema_bull = ema12 > ema26
    above_ma60 = close > ma60

    if above_ma60:
        trend_score += 12.0
    else:
        warnings.append("价格位于60日中期趋势线下方")

    if above_ma20:
        trend_score += 11.0
    else:
        warnings.append("价格位于20日均线下方")

    if ema_bull:
        trend_score += 9.0
    else:
        warnings.append("短期均线未形成多头排列")

    if above_ma20 and above_ma60 and ema_bull:
        reasons.append("站稳20日与60日双趋势线，中短期多头共振")
    elif above_ma20 and ema_bull:
        reasons.append("站稳20日生命线且EMA多头排列")
    elif above_ma20:
        reasons.append("股价站上20日均线")

    # Pillar 2: Quality Momentum (0-28) — rewards smooth R^2 trend + 60-day persistence
    mom_60 = float(last["mom_60"]) if not pd.isna(last["mom_60"]) else 0.0
    mom_r2_clamped = float(np.clip(mom_r2, -0.5, 1.5))
    mom_score = max(0.0, min(18.0, (mom_r2_clamped + 0.1) / 1.1 * 18.0))
    ret60_bonus = float(np.clip((mom_60 + 0.03) / 0.22 * 10.0, 0.0, 10.0))
    momentum_score = mom_score + ret60_bonus
    if mom_r2 >= 0.20:
        reasons.append(f"25日上升通道平滑(动量质量{mom_r2:.2f})")
    elif mom_60 > 0.06:
        reasons.append(f"近60日中期趋势稳健({mom_60*100:+.1f}%)")
    elif mom_20 > 0.04:
        reasons.append(f"近20日表现强势({mom_20*100:+.1f}%)")

    # Pillar 3: Volume & MACD Resonance (0-16)
    vp_score = 0.0
    if macd_hist > 0:
        vp_score += 6.0
        if macd_hist > prev_macd:
            vp_score += 3.0
            reasons.append("MACD红柱动能持续放大")
    elif macd_hist > prev_macd:
        vp_score += 3.0

    if 0.90 <= vol_ratio <= 2.6:
        vp_score += 7.0
        if vol_ratio >= 1.25 and pct_chg > 0:
            reasons.append(f"放量上涨配合良好(量比{vol_ratio:.2f})")
    elif vol_ratio > 2.6:
        vp_score += 2.0
        warnings.append(f"成交量异常放大(量比{vol_ratio:.2f})，防短线冲高回落")
    else:
        vp_score += 3.0

    # Pillar 4: Low-Volatility Stability & Anti-Chase (0-24) — strong A-share alpha factor
    bias_ma20 = (close / ma20 - 1.0) if ma20 > 0 else 0.0
    risk_score = 0.0
    if 42.0 <= rsi14 <= 72.0:
        risk_score += 11.0
    elif 30.0 <= rsi14 < 42.0:
        risk_score += 7.0
    elif rsi14 > 76.0:
        risk_score += 0.0
        warnings.append(f"RSI={rsi14:.1f} 短线过热，严禁追高")
    else:
        risk_score += 4.0

    # Penalize chasing stocks stretched >9% above MA20 (eliminates pulse-top chases)
    if bias_ma20 > 0.10:
        risk_score = max(0.0, risk_score - 8.0)
        warnings.append(f"偏离20日均线高达 +{bias_ma20*100:.1f}%，防短线脉冲回落")
    elif bias_ma20 > 0.07:
        risk_score = max(0.0, risk_score - 3.0)

    # Enhanced low-volatility stability bonus (proven top factor on Main-Board stocks)
    vol_bonus = float(np.clip((0.52 - vol_20) / 0.34 * 13.0, 0.0, 13.0))
    risk_score += vol_bonus

    total_score = round(float(np.clip(trend_score + momentum_score + vp_score + risk_score, 0.0, 100.0)), 1)

    return {
        "symbol": symbol,
        "name": meta.name,
        "category": meta.category,
        "asset_type": meta.asset_type,
        "close": round(close, 3),
        "pct_chg": round(pct_chg, 2),
        "ret_5d": round(ret_5d, 2),
        "ret_20d": round(mom_20 * 100.0, 2),
        "ma5": round(ma5, 3),
        "ma20": round(ma20, 3),
        "ma60": round(ma60, 3),
        "bias_ma20_pct": round(bias_ma20 * 100.0, 2),
        "rsi14": round(rsi14, 1),
        "atr14": round(atr14, 3),
        "vol_ratio": round(vol_ratio, 2),
        "mom_r2": round(mom_r2, 3),
        "above_ma20": above_ma20,
        "ema_bull": ema_bull,
        "above_ma60": above_ma60,
        "score": total_score,
        "reasons": reasons[:3] or ["趋势与量价综合指标平稳"],
        "warnings": warnings[:2],
        "last_date": ind.index[-1].strftime("%Y-%m-%d"),
    }


def generate_daily_decision(
    pool: str = "stock",
    custom_symbols: Optional[List[str]] = None,
    risk_style: str = "balanced",
    max_holdings: int = 3,
    source: str = "auto",
    refresh: bool = False,
    account: Optional[PaperTradingAccount] = None,
    end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate tomorrow's explicit SELL / HOLD / BUY decision sheet based on real/paper holdings."""
    acct = account or PaperTradingAccount()
    summary = acct.get_summary()
    profile = RISK_PROFILES.get(risk_style, RISK_PROFILES["balanced"])
    max_holdings = max(1, min(8, int(max_holdings)))

    # Determine candidate symbols
    saved_watchlist = acct.get_watchlist()
    if custom_symbols:
        candidate_syms = [normalize_symbol(s) for s in custom_symbols if s.strip()]
    elif pool == "watchlist" and saved_watchlist:
        candidate_syms = list(saved_watchlist)
    elif pool == "etf":
        candidate_syms = [x.symbol for x in ZERO_THRESHOLD_ETF_POOL]
    else:
        candidate_syms = [x.symbol for x in DEFAULT_STOCK_POOL]

    held_map = {p["symbol"]: p for p in summary["positions"]}
    all_symbols = list(dict.fromkeys(list(held_map.keys()) + candidate_syms + [DEFAULT_BENCHMARK_SYMBOL]))

    end_dt = pd.Timestamp(end_date) if end_date else pd.Timestamp(datetime.now().strftime("%Y-%m-%d"))
    start_str = (end_dt - timedelta(days=260)).strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    svc = MarketDataService()
    market_data, data_sources = svc.get_universe_history(
        all_symbols, start_date=start_str, end_date=end_str, source=source, refresh=refresh
    )
    if not market_data:
        raise RuntimeError("未能获取到任何行情数据，请检查网络或股票代码。")

    # Update mark-to-market prices on current positions only when real live data was fetched
    latest_prices = {
        sym: float(df["close"].iloc[-1])
        for sym, df in market_data.items()
        if not df.empty and str(data_sources.get(sym, "")).startswith("live")
    }
    if latest_prices:
        acct.mark_to_market(latest_prices)
    summary = acct.get_summary()
    held_map = {p["symbol"]: p for p in summary["positions"]}

    # Score every symbol in candidate + held
    scored_map: Dict[str, Dict[str, Any]] = {}
    for sym in dict.fromkeys(list(held_map.keys()) + candidate_syms):
        if sym in market_data and len(market_data[sym]) >= 25:
            scored_map[sym] = _score_single_asset(sym, market_data[sym])

    if not scored_map:
        raise RuntimeError("有效行情数据不足（需至少25个交易日），无法生成决策。")

    # Enrich held stocks + top technical candidates with real-time announcements & news (0 AI Token)
    if source != "demo":
        top_tech_syms = [
            s for s, _ in sorted(scored_map.items(), key=lambda kv: kv[1]["score"], reverse=True)[:8]
        ]
        enrich_syms = list(dict.fromkeys(list(held_map.keys()) + top_tech_syms))
        for sym in enrich_syms:
            d = scored_map.get(sym)
            if not d or d.get("asset_type") == "etf":
                continue
            cat = analyze_stock_catalysts(sym, stock_name=d["name"], include_news=True)
            d["quant_score"] = d["score"]
            d["catalyst_score"] = cat["catalyst_score"]
            d["sentiment_label"] = cat["sentiment_label"]
            d["veto_buy"] = cat["veto_buy"]
            d["veto_reason"] = cat["veto_reason"]
            d["catalyst_highlights"] = cat["highlights"]
            d["catalyst_items"] = cat["items"][:4]
            d["strategy_adj"] = cat["strategy_adjustment"]
            d["score"] = round(float(np.clip(d["score"] + cat["catalyst_score"], 0.0, 100.0)), 1)
            if cat["veto_buy"]:
                d["warnings"] = [f"重大利空排雷：{cat['veto_reason']}"] + list(d.get("warnings") or [])
            elif cat["bull_tags"]:
                d["reasons"] = list(d.get("reasons") or []) + [f"消息面利好：{'、'.join(cat['bull_tags'][:2])}"]
            elif cat["bear_tags"]:
                d["warnings"] = list(d.get("warnings") or []) + [f"公告风险提示：{'、'.join(cat['bear_tags'][:2])}"]

    # Benchmark & breadth market temperature
    cand_scores = [scored_map[s] for s in candidate_syms if s in scored_map]
    breadth_pct = round(
        (sum(1 for x in cand_scores if x["above_ma20"]) / max(1, len(cand_scores))) * 100.0, 1
    )
    bm_above_ma20 = True
    if DEFAULT_BENCHMARK_SYMBOL in market_data and len(market_data[DEFAULT_BENCHMARK_SYMBOL]) >= 25:
        bm_diag = _score_single_asset(DEFAULT_BENCHMARK_SYMBOL, market_data[DEFAULT_BENCHMARK_SYMBOL])
        bm_above_ma20 = bm_diag["above_ma20"]

    if breadth_pct >= 55.0 and bm_above_ma20:
        market_regime = "强势多头 · 积极做多"
        allowed_exposure = profile["max_exposure"]
    elif breadth_pct >= 32.0:
        market_regime = "结构震荡 · 精选控仓"
        allowed_exposure = profile["osc_exposure"]
    else:
        market_regime = "偏弱防御 · 严控仓位"
        allowed_exposure = profile["bear_exposure"]

    # Step 1: Evaluate every currently held stock -> SELL or HOLD
    sell_orders: List[Dict[str, Any]] = []
    hold_list: List[Dict[str, Any]] = []
    est_sell_proceeds = 0.0

    for sym, pos in held_map.items():
        diag = scored_map.get(sym)
        if diag is None:
            continue
        adj = diag.get("strategy_adj") or compute_catalyst_strategy_adjustment(0.0, False)
        close = diag["close"]
        avg_cost = float(pos["avg_cost"])
        shares = int(pos["shares"])
        pnl_pct = round(((close / avg_cost) - 1.0) * 100.0, 2) if avg_cost > 0 else 0.0
        pnl_amt = round((close - avg_cost) * shares, 2)

        eff_hard_stop = profile["hard_stop"] * float(adj["hard_stop_mult"])
        eff_atr_mult = profile["atr_mult"] * float(adj["atr_stop_mult_scale"])
        eff_tp_mult = 2.8 * float(adj["take_profit_scale"])

        hard_stop_px = round(avg_cost * (1.0 - eff_hard_stop), 3)
        atr_stop_px = round(max(0.01, close - eff_atr_mult * diag["atr14"]), 3)
        stop_protect_px = round(max(hard_stop_px, atr_stop_px), 3)
        tp_px = round(max(close * (1.0 + 0.08 * float(adj["take_profit_scale"])), close + eff_tp_mult * diag["atr14"]), 3)

        sell_reason = ""
        sell_urgency = "中"
        if adj.get("force_exit_if_held"):
            sell_reason = f"【消息面排雷清仓】{diag.get('veto_reason') or adj['action_note']}，系统自动触发优先避险卖出"
            sell_urgency = "高"
        elif close <= hard_stop_px:
            sell_reason = f"触发动态硬止损线（已亏 {pnl_pct:.1f}%，跌破{adj['mode']}止损价 {hard_stop_px:.2f}），建议果断止损"
            sell_urgency = "高"
        elif adj.get("strict_ma20_exit") and (not diag["above_ma20"]):
            sell_reason = f"存在偏空公告且股价跌破20日生命线({diag['ma20']:.2f})，防御收紧模式提前触发卖出"
            sell_urgency = "高"
        elif (not diag["above_ma20"]) and (not diag["ema_bull"]):
            sell_reason = f"跌破20日生命线({diag['ma20']:.2f})且均线走弱，右侧趋势破坏，建议逢高离场"
            sell_urgency = "高"
        elif diag["rsi14"] >= 82.0 and pnl_pct >= 12.0:
            sell_reason = f"短线严重超买(RSI={diag['rsi14']:.1f})且已盈利 {pnl_pct:+.1f}%，建议分批止盈锁定利润"
            sell_urgency = "中"
        elif diag["score"] < 45.0 and not diag["above_ma20"]:
            sell_reason = f"综合评分降至 {diag['score']:.0f} 分且位于均线下方，建议卖出腾挪资金"
            sell_urgency = "中"

        if sell_reason:
            est_amt = round(shares * close, 2)
            est_sell_proceeds += est_amt * 0.998
            sell_orders.append(
                {
                    "symbol": sym,
                    "name": diag["name"],
                    "category": diag["category"],
                    "action": "SELL",
                    "action_label": "建议卖出",
                    "urgency": sell_urgency,
                    "shares": shares,
                    "ref_price": close,
                    "avg_cost": round(avg_cost, 3),
                    "est_amount": est_amt,
                    "pnl_pct": pnl_pct,
                    "pnl_amt": pnl_amt,
                    "score": diag["score"],
                    "strategy_mode": adj["mode"],
                    "adaptation_note": adj["action_note"],
                    "reason": sell_reason,
                }
            )
        else:
            hold_list.append(
                {
                    "symbol": sym,
                    "name": diag["name"],
                    "category": diag["category"],
                    "action": "HOLD",
                    "action_label": "继续持有",
                    "shares": shares,
                    "ref_price": close,
                    "avg_cost": round(avg_cost, 3),
                    "market_value": round(shares * close, 2),
                    "pnl_pct": pnl_pct,
                    "pnl_amt": pnl_amt,
                    "score": diag["score"],
                    "stop_loss": stop_protect_px,
                    "take_profit": tp_px,
                    "strategy_mode": adj["mode"],
                    "adaptation_note": adj["action_note"],
                    "sentiment_label": diag.get("sentiment_label", "消息面中性"),
                    "reason": "；".join(diag["reasons"]),
                }
            )

    # Step 2: Select BUY candidates from unheld pool stocks
    total_equity = float(summary["total_equity"])
    held_mv = sum(item["market_value"] for item in hold_list)
    est_cash_after_sells = float(summary["cash"]) + est_sell_proceeds
    max_new_invest = max(0.0, total_equity * allowed_exposure - held_mv)
    buy_budget_total = min(est_cash_after_sells * 0.99, max_new_invest)

    slots_left = max(0, max_holdings - len(hold_list))
    held_syms_keep = {x["symbol"] for x in hold_list}
    sold_syms = {x["symbol"] for x in sell_orders}

    eligible: List[Dict[str, Any]] = []
    for sym in candidate_syms:
        if sym in held_syms_keep or sym in sold_syms or sym not in scored_map:
            continue
        d = scored_map[sym]
        adj = d.get("strategy_adj") or compute_catalyst_strategy_adjustment(0.0, False)
        eff_min_score = profile["min_buy_score"] + float(adj["min_buy_score_delta"])
        if (
            (not d.get("veto_buy", False))
            and float(adj["position_scale"]) > 0.0
            and d["score"] >= eff_min_score
            and d["above_ma20"]
            and d["ema_bull"]
            and d["rsi14"] < 74.0
            and d.get("bias_ma20_pct", 0.0) <= 10.5
        ):
            eligible.append(d)

    eligible.sort(key=lambda x: x["score"], reverse=True)

    buy_orders: List[Dict[str, Any]] = []
    cost_cfg = AShareCostConfig()
    if slots_left > 0 and buy_budget_total >= 250.0 and allowed_exposure > 0.05 and eligible:
        picked = eligible[:slots_left]
        remaining_budget = buy_budget_total

        for idx, d in enumerate(picked):
            adj = d.get("strategy_adj") or compute_catalyst_strategy_adjustment(0.0, False)
            slots_rem = len(picked) - idx
            dyn_cap = min(0.95 if total_equity < 5000 else 0.45, profile["max_single_weight"] * float(adj["position_scale"]) * (2.2 if total_equity < 5000 else 1.0))
            per_slot_cap = total_equity * dyn_cap
            slot_budget = min(per_slot_cap, (remaining_budget / slots_rem) * min(1.0, float(adj["position_scale"])))
            px = d["close"]
            shares = round_lots(slot_budget / px, 100) if px > 0 else 0
            if shares < 100:
                continue
            est_amt = round(shares * px, 2)
            remaining_budget = max(0.0, remaining_budget - est_amt)

            rt_fee = calc_order_fee(d["symbol"], "BUY", est_amt, cost_cfg) + calc_order_fee(d["symbol"], "SELL", est_amt, cost_cfg)
            fee_drag_pct = round((rt_fee / est_amt) * 100.0, 2) if est_amt > 0 else 0.0
            fee_note = (
                f"小额提示：该笔个股往返佣金+印花税约占 {fee_drag_pct:.1f}%（最低5元佣金磨损较大，小资金优先推荐免印花税的低费ETF轮动）。"
                if (not is_etf_symbol(d["symbol"]) and fee_drag_pct >= 1.0)
                else ""
            )

            eff_hard_stop = profile["hard_stop"] * float(adj["hard_stop_mult"])
            eff_atr_mult = profile["atr_mult"] * float(adj["atr_stop_mult_scale"])
            eff_tp_mult = 3.0 * float(adj["take_profit_scale"])

            hard_stop = px * (1.0 - eff_hard_stop)
            atr_stop = px - eff_atr_mult * d["atr14"]
            stop_px = round(max(hard_stop, atr_stop), 3)
            tp_px = round(max(px * (1.0 + 0.10 * float(adj["take_profit_scale"])), px + eff_tp_mult * d["atr14"]), 3)
            weight_pct = round((est_amt / total_equity) * 100.0, 1) if total_equity > 0 else 0.0

            buy_orders.append(
                {
                    "symbol": d["symbol"],
                    "name": d["name"],
                    "category": d["category"],
                    "action": "BUY",
                    "action_label": "建议买入",
                    "score": d["score"],
                    "ref_price": px,
                    "buy_zone": f"{px * 0.99:.2f} ~ {px * 1.015:.2f}",
                    "shares": shares,
                    "est_amount": est_amt,
                    "weight_pct": weight_pct,
                    "stop_loss": stop_px,
                    "take_profit": tp_px,
                    "ret_5d": d["ret_5d"],
                    "ret_20d": d["ret_20d"],
                    "rsi14": d["rsi14"],
                    "strategy_mode": adj["mode"],
                    "adaptation_note": (adj["action_note"] + (" " + fee_note if fee_note else "")).strip(),
                    "fee_drag_pct": fee_drag_pct,
                    "sentiment_label": d.get("sentiment_label", "消息面中性"),
                    "reasons": d["reasons"],
                    "warnings": d["warnings"],
                }
            )

    # Step 3: Build ranked watchlist table for transparency
    all_ranked = sorted(scored_map.values(), key=lambda x: x["score"], reverse=True)
    buy_set = {x["symbol"] for x in buy_orders}
    sell_set = {x["symbol"] for x in sell_orders}
    ranked_table = []
    for d in all_ranked:
        if d["symbol"] in sell_set:
            tag = "建议卖出"
        elif d["symbol"] in buy_set:
            tag = "建议买入"
        elif d["symbol"] in held_syms_keep:
            tag = "继续持有"
        elif d["score"] >= profile["min_buy_score"] and d["above_ma20"]:
            tag = "强势备选"
        else:
            tag = "暂观望"
        ranked_table.append({**d, "decision_tag": tag})

    # Build one-sentence executive headline
    as_of_date = max(d["last_date"] for d in scored_map.values())
    if not sell_orders and not buy_orders and not hold_list:
        headline = f"明日建议：当前市场温度偏弱（达标率 {breadth_pct}%），暂无符合高胜率标准的标的，建议空仓观望、保护本金。"
    elif not sell_orders and not buy_orders and hold_list:
        headline = f"明日建议：无需调仓！继续持有现有的 {len(hold_list)} 只股票，严格盯紧移动止损位即可。"
    else:
        parts = []
        if sell_orders:
            parts.append(f"卖出 {len(sell_orders)} 只（" + "、".join(x["name"] for x in sell_orders) + "）")
        if buy_orders:
            parts.append(f"买入 {len(buy_orders)} 只（" + "、".join(x["name"] for x in buy_orders) + "）")
        if hold_list:
            parts.append(f"继续持有 {len(hold_list)} 只")
        headline = "明日操作清单：建议 " + "，".join(parts) + "。"

    planned_mv = held_mv + sum(x["est_amount"] for x in buy_orders)
    planned_exposure = round((planned_mv / total_equity) * 100.0, 1) if total_equity > 0 else 0.0

    return {
        "as_of_date": as_of_date,
        "risk_style": risk_style,
        "risk_style_label": profile["label"],
        "market_regime": market_regime,
        "breadth_pct": breadth_pct,
        "allowed_exposure_pct": round(allowed_exposure * 100.0, 1),
        "planned_exposure_pct": planned_exposure,
        "headline": headline,
        "account": {
            "total_equity": summary["total_equity"],
            "cash": summary["cash"],
            "market_value": summary["market_value"],
            "positions_count": len(summary["positions"]),
        },
        "sell_orders": sell_orders,
        "buy_orders": buy_orders,
        "hold_list": hold_list,
        "ranked_pool": ranked_table,
        "watchlist": saved_watchlist,
        "data_sources": {k: data_sources.get(k, "unknown") for k in scored_map},
    }
