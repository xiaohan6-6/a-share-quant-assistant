"""Independent AI Simulated Fund Portfolio Ledger (Track 2 Strategy Verification).

Rules (strictly matching user specification):
- Completely separate from the user's real fund holdings (Track 1).
- Uninvested simulated cash earns 0% (no Yu'ebao yield -> pure strategy alpha).
- No cap on number of concurrent simulated funds: whenever a top-2 eligible sector
  fund is recommended and not yet held in the AI sim portfolio, auto-buys ¥1,000
  (reusing idle cash first, topping up total_injected only when cash < ¥1,000).
- Realistic fees deducted on every transaction & day:
  * 0% buy fee (C-class feeder funds)
  * 0.25%/year daily C-class service fee accrued on held positions
  * 0% sell fee if held >= 7 calendar days; 1.5% penalty fee if emergency-sold < 7 days
- Full action coverage:
  * Auto-BUY ¥1,000 on eligible Top-2 picks not yet held
  * Auto-PARTIAL-SELL (50%) when held >= 7 days & gain >= +15% (lock profits!)
  * Auto-FULL-SELL on MA20 break, confirmed severe bad news, trailing TP (-5% from >=+12% peak),
    7-day rebalance drop-out (when >=7 days), or flexible <7-day emergency stop-loss (paying 1.5% fee!)
- Seeded transparently from 2026-12-14 (大消费联接C 012857 ¥1,000 @ 0.750) and
  2026-12-15 (AI通信联接C 007818 ¥1,000 @ 0.408).
"""

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

PER_FUND_BUY_AMOUNT = 1000.0
ANNUAL_C_SERVICE_FEE = 0.0025
SHORT_HOLD_PENALTY_RATE = 0.015
# Statutory ETF feeder fund exposure: 90%-95% target ETF + ~5.5% cash reserve for redemptions
FEEDER_EXPOSURE_RATIO = 0.945


def build_initial_sim_ledger() -> Dict[str, Any]:
    """Seed the AI simulation ledger starting from 2026-12-14 as requested."""
    return {
        "started_at": "2026-12-14",
        "last_eval_date": "2026-12-15",
        "total_injected": 2000.0,
        "cash": 0.0,
        "realized_pnl": 0.0,
        "total_fees_paid": 0.0,
        "closed_wins": 0,
        "closed_losses": 0,
        "holdings": [
            {
                "symbol": "159928",
                "fund_code": "012857",
                "fund_short": "大消费联接C",
                "buy_date": "2026-12-14",
                "entry_price": 0.750,
                "peak_price": 0.750,
                "units": round(1000.0 / 0.750, 6),
                "cost_basis": 1000.0,
                "partial_tp_done": False,
                "last_fee_date": "2026-12-15",
            },
            {
                "symbol": "515880",
                "fund_code": "007818",
                "fund_short": "AI通信联接C",
                "buy_date": "2026-12-15",
                "entry_price": 0.408,
                "peak_price": 0.408,
                "units": round(1000.0 / 0.408, 6),
                "cost_basis": 1000.0,
                "partial_tp_done": False,
                "last_fee_date": "2026-12-15",
            },
        ],
        "history": [
            {
                "date": "2026-12-14",
                "action": "买入",
                "fund_code": "012857",
                "fund_short": "大消费联接C",
                "amount": 1000.0,
                "price": 0.750,
                "fee": 0.0,
                "pnl": 0.0,
                "reason": "策略首推达标第1名，模拟买入¥1000",
            },
            {
                "date": "2026-12-15",
                "action": "买入",
                "fund_code": "007818",
                "fund_short": "AI通信联接C",
                "amount": 1000.0,
                "price": 0.408,
                "fee": 0.0,
                "pnl": 0.0,
                "reason": "策略推荐达标新赛道，模拟买入¥1000",
            },
        ],
    }


def load_sim_ledger(path: Optional[Path] = None, raw_json: str = "") -> Dict[str, Any]:
    """Load the newest valid AI sim ledger from env JSON, file path, or initial seed."""
    candidates: List[Dict[str, Any]] = []
    if raw_json and raw_json.strip():
        try:
            obj = json.loads(raw_json)
            if isinstance(obj, dict) and "holdings" in obj:
                candidates.append(obj)
        except Exception:
            pass
    if path and Path(path).exists():
        try:
            obj = json.loads(Path(path).read_text(encoding="utf-8"))
            if isinstance(obj, dict) and "holdings" in obj:
                candidates.append(obj)
        except Exception:
            pass
    if not candidates:
        return build_initial_sim_ledger()
    candidates.sort(key=lambda d: (str(d.get("last_eval_date") or ""), len(d.get("history") or [])), reverse=True)
    return candidates[0]


def save_sim_ledger(ledger: Dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")


def _feeder_return_ratio(cur_etf_px: float, entry_etf_px: float) -> float:
    """Convert underlying 100%-equity ETF price move into realistic ~94.5%-equity feeder NAV ratio."""
    if entry_etf_px <= 0:
        return 1.0
    raw_ret = (cur_etf_px / entry_etf_px) - 1.0
    return max(0.01, 1.0 + raw_ret * FEEDER_EXPOSURE_RATIO)


def _parse_date(date_str: str, fallback: datetime) -> datetime:
    try:
        return datetime.strptime(date_str[:10], "%Y-%m-%d")
    except Exception:
        return fallback


def step_ai_sim_portfolio(
    ledger: Dict[str, Any],
    report: Dict[str, Any],
    commit_trades: bool = True,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Evaluate & (when commit_trades=True and not yet run today) execute today's AI sim trades.

    Returns a clean summary dict + updated ledger (original dict is not mutated if commit_trades=False).
    """
    cur_dt = now or datetime.now()
    today_str = str(report.get("date") or cur_dt.strftime("%Y-%m-%d"))
    state = json.loads(json.dumps(ledger))  # deep copy

    rank_by_sym: Dict[str, Dict[str, Any]] = {
        r["symbol"]: r for r in (report.get("rankings") or [])
    }
    sh_pct = float(report.get("sh_pct", 0.0))
    is_rebalance_day = bool(report.get("is_rebalance_day", False))
    eligible_picks = [r for r in (report.get("rankings") or []) if r.get("eligible")]
    top2_syms = {r["symbol"] for r in eligible_picks[:2]}

    already_evaluated_today = str(state.get("last_eval_date") or "") >= today_str
    do_execute = commit_trades and (not already_evaluated_today)

    today_actions: List[str] = []

    # 1. Auto-calibrate yesterday's 14:30 provisional entry_price to actual 15:00 official close,
    #    accrue daily C-class service fee, and update peak prices on existing simulated holdings.
    for h in state["holdings"]:
        sym = h["symbol"]
        r = rank_by_sym.get(sym)
        if not r:
            continue
        if h.get("provisional_entry") and str(h.get("buy_date")) < today_str:
            exact_entry = float((r.get("entry_close_map") or {}).get(h["buy_date"], 0.0))
            if exact_entry > 0:
                h["entry_price"] = round(exact_entry, 4)
                h["peak_price"] = max(float(h.get("peak_price", exact_entry)), exact_entry)
            h["provisional_entry"] = False

        px = float(r["live_price"])
        if px > float(h.get("peak_price", 0.0)):
            h["peak_price"] = round(px, 4)

        if do_execute:
            last_fee_dt = _parse_date(str(h.get("last_fee_date") or h["buy_date"]), cur_dt)
            cal_gap = max(0, (cur_dt.date() - last_fee_dt.date()).days)
            if cal_gap > 0:
                fee_ratio = ANNUAL_C_SERVICE_FEE * cal_gap / 365.0
                cur_val = float(h["cost_basis"]) * _feeder_return_ratio(px, float(h["entry_price"])) * float(h.get("fee_factor", 1.0))
                fee_rmb = cur_val * fee_ratio
                h["fee_factor"] = round(float(h.get("fee_factor", 1.0)) * (1.0 - fee_ratio), 6)
                state["total_fees_paid"] = round(float(state.get("total_fees_paid", 0.0)) + fee_rmb, 4)
                h["last_fee_date"] = today_str

    # 2. Evaluate SELL / PARTIAL TAKE-PROFIT on held simulated funds
    if do_execute:
        remaining_holdings: List[Dict[str, Any]] = []
        for h in state["holdings"]:
            sym = h["symbol"]
            r = rank_by_sym.get(sym)
            if not r:
                remaining_holdings.append(h)
                continue

            px = float(r["live_price"])
            cur_pct = float(r.get("pct_chg", 0.0))
            bias20_pct = float(r.get("bias20_pct", 0.0))
            news_sc = float(r.get("news_score", 0.0))
            entry_px = float(h["entry_price"])
            peak_px = max(entry_px, float(h.get("peak_price", entry_px)), px)
            fee_fac = float(h.get("fee_factor", 1.0))
            nav_ratio = _feeder_return_ratio(px, entry_px) * fee_fac
            peak_ratio = _feeder_return_ratio(peak_px, entry_px) * fee_fac
            pnl_pct = (nav_ratio - 1.0) * 100.0
            max_gain_pct = (peak_ratio - 1.0) * 100.0
            pb_peak_pct = ((nav_ratio / peak_ratio) - 1.0) * 100.0 if peak_ratio > 0 else 0.0

            bdt = _parse_date(str(h["buy_date"]), cur_dt)
            held_days = max(0, (cur_dt.date() - bdt.date()).days)
            can_sell_free = held_days >= 7

            need_exit_ma = not bool(r.get("live_above_ma20", True))
            need_exit_news = bool(r.get("news_exit_warn", False)) and (cur_pct <= -1.2 or news_sc <= -7.0)
            need_exit_panic = (sh_pct <= -1.8) and (cur_pct <= -2.0)
            need_exit_trail = (max_gain_pct >= 12.0) and (pb_peak_pct <= -5.0)
            need_exit_rotate = is_rebalance_day and (sym not in top2_syms)

            severe_bleed = (pnl_pct <= -4.5) and (cur_pct < 0.0)
            severe_break = bias20_pct <= -1.5
            severe_news_drop = (bool(r.get("news_exit_warn", False)) and cur_pct <= -1.5) or (news_sc <= -7.5)
            severe_crash = (cur_pct <= -3.0) or (sh_pct <= -1.8 and cur_pct <= -2.0)

            full_sell_reason = ""
            if can_sell_free and (need_exit_ma or need_exit_news or need_exit_panic or need_exit_trail or need_exit_rotate):
                if need_exit_news:
                    full_sell_reason = "突发重大利空提前止损"
                elif need_exit_panic:
                    full_sell_reason = "大盘与板块同步急跌避险"
                elif need_exit_trail:
                    full_sell_reason = f"移动止盈(最高+{max_gain_pct:.1f}%回撤{pb_peak_pct:.1f}%)"
                elif need_exit_ma:
                    full_sell_reason = "跌破20日线止损"
                else:
                    full_sell_reason = "调仓日掉出前2名换仓"
            elif (not can_sell_free) and (severe_bleed or severe_break or severe_news_drop or severe_crash):
                if severe_news_drop:
                    full_sell_reason = "未满7天突发重大利空硬止损(扣1.5%费)"
                elif severe_bleed:
                    full_sell_reason = f"未满7天累计浮亏{pnl_pct:.1f}%硬止损(扣1.5%费)"
                elif severe_crash:
                    full_sell_reason = f"未满7天急跌{cur_pct:.1f}%硬止损(扣1.5%费)"
                else:
                    full_sell_reason = f"未满7天深破20日线({bias20_pct:.1f}%)硬止损(扣1.5%费)"

            if full_sell_reason:
                gross = float(h["cost_basis"]) * nav_ratio
                fee = 0.0 if can_sell_free else round(gross * SHORT_HOLD_PENALTY_RATE, 2)
                net = gross - fee
                pnl_rmb = net - float(h["cost_basis"])
                state["cash"] = round(float(state["cash"]) + net, 2)
                state["realized_pnl"] = round(float(state["realized_pnl"]) + pnl_rmb, 2)
                state["total_fees_paid"] = round(float(state["total_fees_paid"]) + fee, 2)
                if pnl_rmb >= 0:
                    state["closed_wins"] = int(state.get("closed_wins", 0)) + 1
                else:
                    state["closed_losses"] = int(state.get("closed_losses", 0)) + 1
                state["history"].append(
                    {
                        "date": today_str,
                        "action": "卖出",
                        "fund_code": h["fund_code"],
                        "fund_short": h["fund_short"],
                        "amount": round(net, 2),
                        "price": round(px, 3),
                        "fee": fee,
                        "pnl": round(pnl_rmb, 2),
                        "reason": full_sell_reason,
                    }
                )
                today_actions.append(
                    f"模拟卖出 {h['fund_short']}({h['fund_code']}) 收回¥{net:.0f}（盈亏{pnl_rmb:+.1f}元｜{full_sell_reason}）"
                )
            elif can_sell_free and (pnl_pct >= 15.0) and (not bool(h.get("partial_tp_done", False))):
                # Partial profit-taking: sell 50% to lock gains!
                sell_cost = float(h["cost_basis"]) * 0.5
                net = sell_cost * nav_ratio
                pnl_rmb = net - sell_cost
                h["cost_basis"] = round(float(h["cost_basis"]) - sell_cost, 2)
                h["partial_tp_done"] = True
                state["cash"] = round(float(state["cash"]) + net, 2)
                state["realized_pnl"] = round(float(state["realized_pnl"]) + pnl_rmb, 2)
                state["closed_wins"] = int(state.get("closed_wins", 0)) + 1
                state["history"].append(
                    {
                        "date": today_str,
                        "action": "减仓止盈",
                        "fund_code": h["fund_code"],
                        "fund_short": h["fund_short"],
                        "amount": round(net, 2),
                        "price": round(px, 3),
                        "fee": 0.0,
                        "pnl": round(pnl_rmb, 2),
                        "reason": f"浮盈达+{pnl_pct:.1f}%，模拟先卖一半落袋",
                    }
                )
                today_actions.append(
                    f"模拟减仓一半 {h['fund_short']}({h['fund_code']}) 落袋¥{net:.0f}（赚{pnl_rmb:+.1f}元）"
                )
                remaining_holdings.append(h)
            else:
                remaining_holdings.append(h)
        state["holdings"] = remaining_holdings

        # 3. Auto-BUY ¥1,000 for any recommended Top-2 eligible fund NOT yet held (no max-count limit!)
        held_syms_now = {h["symbol"] for h in state["holdings"]}
        for pick in eligible_picks[:2]:
            sym = pick["symbol"]
            if sym in held_syms_now:
                continue
            px = float(pick["live_price"])
            if px <= 0:
                continue
            # Use idle cash first (0% yield); inject fresh capital if cash < ¥1,000
            if float(state["cash"]) >= PER_FUND_BUY_AMOUNT:
                state["cash"] = round(float(state["cash"]) - PER_FUND_BUY_AMOUNT, 2)
            else:
                shortfall = PER_FUND_BUY_AMOUNT - float(state["cash"])
                state["cash"] = 0.0
                state["total_injected"] = round(float(state["total_injected"]) + shortfall, 2)

            state["holdings"].append(
                {
                    "symbol": sym,
                    "fund_code": pick["fund_code"],
                    "fund_short": pick["fund_short"],
                    "buy_date": today_str,
                    "entry_price": round(px, 4),
                    "peak_price": round(px, 4),
                    "cost_basis": PER_FUND_BUY_AMOUNT,
                    "fee_factor": 1.0,
                    "provisional_entry": True,
                    "partial_tp_done": False,
                    "last_fee_date": today_str,
                }
            )
            held_syms_now.add(sym)
            state["history"].append(
                {
                    "date": today_str,
                    "action": "买入",
                    "fund_code": pick["fund_code"],
                    "fund_short": pick["fund_short"],
                    "amount": PER_FUND_BUY_AMOUNT,
                    "price": round(px, 3),
                    "fee": 0.0,
                    "pnl": 0.0,
                    "reason": f"策略达标前2名(排第{pick['rank']})，模拟买入¥1000",
                }
            )
            today_actions.append(
                f"模拟买入 {pick['fund_short']}({pick['fund_code']}) ¥{PER_FUND_BUY_AMOUNT:.0f}（排第{pick['rank']}）"
            )

        state["last_eval_date"] = today_str
    else:
        # If already evaluated today, read today's logged actions from history for display
        for ev in state.get("history") or []:
            if ev.get("date") == today_str:
                today_actions.append(
                    f"模拟{ev['action']} {ev['fund_short']}({ev['fund_code']}) ¥{ev['amount']:.0f}"
                )

    # 4. Mark-to-market live valuation of AI sim portfolio (idle cash earns 0%)
    holdings_view: List[Dict[str, Any]] = []
    market_val = 0.0
    for h in state["holdings"]:
        r = rank_by_sym.get(h["symbol"])
        px = float(r["live_price"]) if r else float(h["entry_price"])
        cost = float(h["cost_basis"])
        fee_fac = float(h.get("fee_factor", 1.0))
        val = cost * _feeder_return_ratio(px, float(h["entry_price"])) * fee_fac
        pnl_rmb = val - cost
        pnl_pct = (pnl_rmb / cost * 100.0) if cost > 0 else 0.0
        market_val += val
        holdings_view.append(
            {
                "symbol": h["symbol"],
                "fund_code": h["fund_code"],
                "fund_short": h["fund_short"],
                "buy_date": h["buy_date"],
                "cost_basis": round(cost, 2),
                "market_value": round(val, 2),
                "pnl_rmb": round(pnl_rmb, 2),
                "pnl_pct": round(pnl_pct, 2),
            }
        )

    total_equity = round(market_val + float(state["cash"]), 2)
    total_injected = float(state["total_injected"])
    total_pnl_rmb = round(total_equity - total_injected, 2)
    total_pnl_pct = round((total_pnl_rmb / total_injected * 100.0), 2) if total_injected > 0 else 0.0

    # Format concise 3-line block for WeChat daily briefing
    lines = ["", "【AI 模拟盘对照（每只¥1000｜纯验证策略用）】"]
    if today_actions:
        lines.append("• 今日模拟操作：" + "；".join(today_actions))
    else:
        lines.append("• 今日模拟操作：无新买卖，原模拟持仓不动")

    if holdings_view:
        h_str = "｜".join(
            f"{h['fund_short']}({h['pnl_pct']:+.1f}%)" for h in holdings_view
        )
        lines.append(f"• 模拟持仓({len(holdings_view)}只)：{h_str}")
    else:
        lines.append("• 模拟持仓：当前空仓（闲置现金不计息）")

    lines.append(
        f"• 模拟累计战绩：投入¥{total_injected:.0f} → 现值¥{total_equity:.1f}（{total_pnl_rmb:+.1f}元 / {total_pnl_pct:+.2f}%，已扣真实费率）"
    )

    return {
        "ledger": state,
        "today_actions": today_actions,
        "holdings_view": holdings_view,
        "total_injected": total_injected,
        "cash": round(float(state["cash"]), 2),
        "market_value": round(market_val, 2),
        "total_equity": total_equity,
        "total_pnl_rmb": total_pnl_rmb,
        "total_pnl_pct": total_pnl_pct,
        "summary_block": "\n".join(lines),
    }
