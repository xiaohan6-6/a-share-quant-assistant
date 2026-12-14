"""Live biweekly (10-trading-day) 5-ETF momentum rotation evaluator & alert formatter.

Rules (verified on 2023-2026 real A-share data):
- Universe: 5 zero-threshold, low-lot-price ETFs:
  510300 (沪深300ETF), 510500 (中证500ETF), 510880 (红利ETF),
  518880 (黄金ETF), 513100 (纳指ETF).
- Score: 25-day annualized log-slope * R^2 (smoothness-adjusted momentum).
- Trend Filter: close > 20-day MA and 0.03 <= score <= 3.5.
- Cadence: Rebalance every 10 actual A-share trading days (~2 weeks) from anchor_date.
- Daily Risk Guard: Any held ETF breaking below MA20 triggers an immediate exit alert
  without waiting for the 10-day cycle.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from quant.data.providers import MarketDataService
from quant.data.universe import ZERO_THRESHOLD_ETF_POOL, get_asset_meta, normalize_symbol
from quant.indicators import atr, momentum_score_r2, sma
from quant.realtime import fetch_realtime_quotes

DEFAULT_FIVE_ETFS: List[str] = [x.symbol for x in ZERO_THRESHOLD_ETF_POOL]

# Verified 1:1 off-exchange C-class ETF feeder funds (0 buy fee, 0 sell fee >= 7 calendar days, 10 RMB min)
FUND_FEEDER_MAP: Dict[str, Dict[str, str]] = {
    "510300": {"fund_code": "006131", "fund_name": "华泰柏瑞沪深300ETF联接C", "short_name": "沪深300联接C"},
    "510500": {"fund_code": "004348", "fund_name": "南方中证500ETF联接C", "short_name": "中证500联接C"},
    "510880": {"fund_code": "012762", "fund_name": "华泰柏瑞红利ETF联接C", "short_name": "红利联接C"},
    "518880": {"fund_code": "002611", "fund_name": "博时黄金ETF联接C", "short_name": "黄金联接C"},
    "513100": {"fund_code": "006479", "fund_name": "广发纳斯达克100ETF联接C", "short_name": "纳指100联接C"},
}


def count_trading_days_since(
    trading_dates: pd.DatetimeIndex,
    anchor_date: str,
    today_dt: datetime,
) -> int:
    """Count exact A-share trading days elapsed from anchor_date to today_dt.

    - On anchor_date itself -> 0 (rebalance day 0).
    - On the N-th trading day after anchor_date -> N (works identically at 09:03 premarket
      before today's K-line exists and at 15:15 postmarket after today's K-line exists).
    """
    today_str = today_dt.strftime("%Y-%m-%d")
    if today_str <= anchor_date:
        return 0
    date_strs = sorted({d.strftime("%Y-%m-%d") for d in trading_dates})
    prior_between = [d for d in date_strs if anchor_date < d < today_str]
    # Include today if weekday (Mon-Fri); weekends don't advance trading-day count
    today_inc = 1 if today_dt.weekday() < 5 else 0
    return len(prior_between) + today_inc


def evaluate_etf_rotation(
    symbols: Optional[List[str]] = None,
    lookback: int = 25,
    ma_filter: int = 20,
    min_score: float = 0.03,
    max_score_cap: float = 3.5,
    rebalance_days: int = 10,
    anchor_date: str = "2026-12-14",
    held_symbols: Optional[List[str]] = None,
    source: str = "live",
    refresh: bool = True,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Evaluate current live 5-ETF momentum ranking, lot prices, and biweekly schedule."""
    cur_dt = now or datetime.now()
    today_str = cur_dt.strftime("%Y-%m-%d")
    syms = [normalize_symbol(s) for s in (symbols or DEFAULT_FIVE_ETFS)]
    held_set = {normalize_symbol(s) for s in (held_symbols or [])}

    start_dt = (cur_dt - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
    svc = MarketDataService()
    data, sources = svc.get_universe_history(
        syms, start_date=start_dt, source=source, refresh=refresh
    )
    live_quotes = (
        fetch_realtime_quotes(syms, include_indices=False) if source != "demo" else {}
    )

    ref_dates: Optional[pd.DatetimeIndex] = None
    rankings: List[Dict[str, Any]] = []

    for sym in syms:
        meta = get_asset_meta(sym)
        df = data.get(sym)
        if df is None or df.empty:
            continue
        if ref_dates is None or len(df.index) > len(ref_dates):
            ref_dates = df.index

        c_series = df["close"].astype(float)
        ma_series = sma(c_series, ma_filter)
        sc_series = momentum_score_r2(c_series, lookback)
        atr_series = atr(df, 14)

        last_close = float(c_series.iloc[-1])
        last_ma20 = float(ma_series.iloc[-1]) if not pd.isna(ma_series.iloc[-1]) else last_close
        last_score = float(sc_series.iloc[-1]) if not pd.isna(sc_series.iloc[-1]) else -99.0
        last_atr = float(atr_series.iloc[-1]) if not pd.isna(atr_series.iloc[-1]) else last_close * 0.015
        last_bar_date = df.index[-1].strftime("%Y-%m-%d")

        q = live_quotes.get(sym) or {}
        live_px = float(q.get("price") or last_close)
        pct_chg = float(q.get("pct_chg") or 0.0)

        above_ma20 = last_close > last_ma20
        live_above_ma20 = live_px > last_ma20
        eligible = above_ma20 and (min_score <= last_score <= max_score_cap)
        stop_loss = round(max(0.01, live_px - 2.5 * last_atr), 3)
        lot_cost = round(live_px * 100.0, 1)

        if eligible:
            status = "多头达标"
        elif not above_ma20:
            status = "破20日线·观望"
        elif last_score > max_score_cap:
            status = "短期过热·防追高"
        else:
            status = "动量偏弱"

        feeder = FUND_FEEDER_MAP.get(sym) or {}
        rankings.append(
            {
                "symbol": sym,
                "name": meta.name,
                "fund_code": feeder.get("fund_code", sym),
                "fund_name": feeder.get("fund_name", meta.name),
                "fund_short": feeder.get("short_name", meta.name),
                "category": meta.category,
                "close": round(last_close, 3),
                "live_price": round(live_px, 3),
                "pct_chg": round(pct_chg, 2),
                "lot_cost": lot_cost,
                "ma20": round(last_ma20, 3),
                "atr14": round(last_atr, 3),
                "stop_loss": stop_loss,
                "score": round(last_score, 3),
                "above_ma20": above_ma20,
                "live_above_ma20": live_above_ma20,
                "eligible": eligible,
                "is_held": sym in held_set,
                "status": status,
                "last_bar_date": last_bar_date,
            }
        )

    rankings.sort(key=lambda r: (r["eligible"], r["above_ma20"], r["score"]), reverse=True)
    for idx, item in enumerate(rankings, start=1):
        item["rank"] = idx

    eligible_picks = [r for r in rankings if r["eligible"]]
    top1 = eligible_picks[0] if len(eligible_picks) >= 1 else None
    top2 = eligible_picks[:2]

    elapsed = (
        count_trading_days_since(ref_dates, anchor_date, cur_dt)
        if ref_dates is not None
        else 0
    )
    rebal = max(1, int(rebalance_days))
    rem = elapsed % rebal
    is_rebalance_day = (rem == 0) and (cur_dt.weekday() < 5)
    days_until_next = rebal if rem == 0 else (rebal - rem)
    day_in_cycle = 1 if rem == 0 else (rem + 1)

    held_broken = [
        r for r in rankings if r["is_held"] and (not r["live_above_ma20"] or not r["above_ma20"])
    ]
    # Matches backtest line 86 (`or not current_alloc`): when empty-handed, enter immediately
    # on the very first day any ETF crosses above MA20 + momentum threshold (no waiting 2 weeks!)
    empty_entry_ready = (len(held_set) == 0) and (len(eligible_picks) > 0)

    report: Dict[str, Any] = {
        "date": today_str,
        "anchor_date": anchor_date,
        "rebalance_days": rebal,
        "elapsed_trading_days": elapsed,
        "day_in_cycle": day_in_cycle,
        "days_until_next": days_until_next,
        "is_rebalance_day": is_rebalance_day,
        "held_broken": held_broken,
        "empty_entry_ready": empty_entry_ready,
        "rankings": rankings,
        "top1": top1,
        "top2": top2,
        "defensive_cash": len(eligible_picks) == 0,
        "sources": sources,
    }
    title, content = format_etf_rotation_alert(report)
    report["title"] = title
    report["content"] = content
    return report


def format_etf_rotation_alert(report: Dict[str, Any]) -> tuple[str, str]:
    """Build a crisp, mobile-friendly multi-line alert tailored for <=2000 RMB C-class funds."""
    top1 = report.get("top1")
    top2 = report.get("top2") or []
    rankings = report.get("rankings") or []
    held_broken = report.get("held_broken") or []
    empty_entry_ready = bool(report.get("empty_entry_ready", False))
    days_next = int(report.get("days_until_next", 10))
    is_rebal = bool(report.get("is_rebalance_day", False))

    if held_broken:
        broken_lines = [
            f"• {r['fund_short']} ({r['fund_code']})：现价 {r['live_price']:.3f}，已跌破20日线 {r['ma20']:.3f}"
            for r in held_broken
        ]
        title = f"【基金风控卖出】{held_broken[0]['fund_short']}({held_broken[0]['fund_code']})跌破20日线"
        alt = (
            f"卖出后可换入当前第1名：{top1['fund_short']} ({top1['fund_code']})"
            if top1
            else "5只基金目前均偏弱，卖出后先放余额宝空仓避险。"
        )
        content = "\n".join(
            [
                "【风控触发】",
                *broken_lines,
                "",
                "【操作建议】",
                "若已持满7天，请在今天 15:00 前赎回（0赎回费）。",
                "若未满7天，可等满7天再赎回以避开1.5%罚金。",
                alt,
            ]
        )
        return title, content

    if is_rebal or empty_entry_ready:
        if top1:
            tag = "两周基金调仓日" if is_rebal else "基金起爆买点"
            title = f"【{tag}】买 {top1['fund_short']}({top1['fund_code']})"
            if len(top2) >= 2:
                conclusion_lines = [
                    "请在今天 15:00 前，打开支付宝/天天基金操作：",
                    f"• 预算 ≤ 1000元：只买第1名 {top1['fund_short']} ({top1['fund_code']})",
                    f"• 预算 1000~2000元：对半分买 {top2[0]['fund_short']} ({top2[0]['fund_code']}) + {top2[1]['fund_short']} ({top2[1]['fund_code']})",
                ]
            else:
                conclusion_lines = [
                    "请在今天 15:00 前，打开支付宝/天天基金操作：",
                    f"• 仅 {top1['fund_short']} ({top1['fund_code']}) 站稳多头，可买它（剩余留现金）",
                ]
        else:
            title = "【每日基金分析】今日空仓放余额宝"
            nearest = rankings[0] if rankings else None
            conclusion_lines = ["5只基金今天都偏弱未达标，先空仓放余额宝，不用操作。"]
            if nearest:
                conclusion_lines.append(
                    f"最接近起爆：{nearest['fund_short']} ({nearest['fund_code']})"
                )
    else:
        if top1:
            title = f"【每日基金分析】拿住不动｜第1：{top1['fund_short']}({top1['fund_code']})"
            conclusion_lines = [
                f"今天不是调仓日，按原计划继续拿着即可（距下次调仓还剩 {days_next} 个交易日）。"
            ]
        else:
            title = "【每日基金分析】今日继续空仓"
            nearest = rankings[0] if rankings else None
            conclusion_lines = ["5只基金今天仍未走强，继续空仓放余额宝，不用操作。"]
            if nearest:
                conclusion_lines.append(
                    f"最接近起爆：{nearest['fund_short']} ({nearest['fund_code']})"
                )

    rank_lines: List[str] = []
    for r in rankings[:5]:
        if r["eligible"]:
            tag_txt = "达标可买"
        elif not r["above_ma20"]:
            tag_txt = "观望（破20日线）"
        elif r["score"] < 0:
            tag_txt = "观望（偏弱）"
        else:
            tag_txt = "观望（差一点起爆）"
        rank_lines.append(f"{r['rank']}. {r['fund_short']} ({r['fund_code']})　{tag_txt}")

    content = "\n".join(
        [
            "【今日结论】",
            *conclusion_lines,
            "",
            "【5只基金状态】",
            *rank_lines,
            "",
            "【操作纪律】",
            "C类0申购费，买入后务必持满7天再卖（0赎回费）。",
            "一旦出现买点或跌破20日线，当天会立刻提醒。",
        ]
    )
    return title, content


if __name__ == "__main__":
    rep = evaluate_etf_rotation(source="live", refresh=True)
    print("TITLE:", rep["title"])
    print(rep["content"])
    print("\n--- DETAIL ---")
    for r in rep["rankings"]:
        print(
            f"#{r['rank']} {r['symbol']} {r['name']} ({r['category']}): "
            f"live={r['live_price']:.3f} ({r['pct_chg']:+.2f}%) lot=¥{r['lot_cost']:.0f} "
            f"ma20={r['ma20']:.3f} stop={r['stop_loss']:.3f} score={r['score']:.3f} [{r['status']}]"
        )
