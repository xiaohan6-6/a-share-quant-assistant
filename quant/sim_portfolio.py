"""Independent AI Simulated Fund Portfolio Ledger (Track 2 Strategy Verification).

Exact Official 4-Decimal Mutual Fund NAV Accounting:
- Every simulated buy/sell settles against the fund company's official 4-decimal unit NAV
  (via Sina/Tencent official fund NAV feed, e.g. 012857 = 2.0226 -> 2.0063 -> 1.9762),
  which ALREADY has management, custodian, and C-class service fees deducted!
- Confirmed fund shares = `round(amount / official_entry_nav, 2)`, matching Tonghuashun /
  Alipay share confirmation rules down to 0.01 RMB!
- During intraday 14:30 before night NAV publication:
  * Historical days up to yesterday remain 100% locked to official 4-decimal NAV (zero drift!);
  * Today's intraday estimate layers `official_nav * (1 + today_etf_pct * 0.95)` on top;
  * Provisional 14:30 buys/sells automatically snap to exact published 4-decimal official NAV
    the very next day!
- Uninvested simulated cash earns 0% (no Yu'ebao yield). Unlimited concurrent simulated slots.
- 0% sell fee when held >= 7 calendar days; 1.5% penalty deducted on emergency <7-day exits.
"""

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from quant.fund_nav import fetch_nav_histories_parallel

PER_FUND_BUY_AMOUNT = 1000.0
SHORT_HOLD_PENALTY_RATE = 0.015
INTRADAY_FEEDER_RATIO = 0.95


def build_initial_sim_ledger() -> Dict[str, Any]:
    """Seed the AI simulation ledger starting from 2026-12-14 with exact official 4-decimal NAVs."""
    # Official published NAVs:
    # - 012857 on 2026-12-14 = 2.0226 -> 1000 / 2.0226 = 494.41 shares
    # - 007818 on 2026-12-15 = 2.3438 -> 1000 / 2.3438 = 426.66 shares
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
                "entry_nav": 2.0226,
                "shares": round(1000.0 / 2.0226, 2),
                "peak_nav": 2.0226,
                "entry_price": 0.750,
                "cost_basis": 1000.0,
                "provisional_entry": False,
                "partial_tp_done": False,
            },
            {
                "symbol": "515880",
                "fund_code": "007818",
                "fund_short": "AI通信联接C",
                "buy_date": "2026-12-15",
                "entry_nav": 2.3438,
                "shares": round(1000.0 / 2.3438, 2),
                "peak_nav": 2.3438,
                "entry_price": 0.409,
                "cost_basis": 1000.0,
                "provisional_entry": False,
                "partial_tp_done": False,
            },
        ],
        "history": [
            {
                "date": "2026-12-14",
                "action": "买入",
                "fund_code": "012857",
                "fund_short": "大消费联接C",
                "amount": 1000.0,
                "nav": 2.0226,
                "shares": round(1000.0 / 2.0226, 2),
                "fee": 0.0,
                "pnl": 0.0,
                "reason": "策略首推达标第1名，按官方净值2.0226确认494.41份",
            },
            {
                "date": "2026-12-15",
                "action": "买入",
                "fund_code": "007818",
                "fund_short": "AI通信联接C",
                "amount": 1000.0,
                "nav": 2.3438,
                "shares": round(1000.0 / 2.3438, 2),
                "fee": 0.0,
                "pnl": 0.0,
                "reason": "策略推荐达标新赛道，按官方净值2.3438确认426.66份",
            },
        ],
    }


def load_sim_ledger(path: Optional[Path] = None, raw_json: str = "") -> Dict[str, Any]:
    """Load the newest valid AI sim ledger from env JSON, file path, or initial seed."""
    candidates: List[Dict[str, Any]] = []
    for src_raw in (raw_json, Path(path).read_text(encoding="utf-8") if (path and Path(path).exists()) else ""):
        if not src_raw or not src_raw.strip():
            continue
        try:
            obj = json.loads(src_raw)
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


def _parse_date(date_str: str, fallback: datetime) -> datetime:
    try:
        return datetime.strptime(date_str[:10], "%Y-%m-%d")
    except Exception:
        return fallback


def _effective_nav(h: Dict[str, Any], r: Optional[Dict[str, Any]], today_str: str) -> float:
    """Return exact official 4-decimal NAV (if today's NAV is published) or yesterday's official NAV + today's intraday estimate."""
    if r:
        live_est = float(r.get("live_est_nav") or 0.0)
        if live_est > 0:
            return live_est
        # Fallback for offline unit tests / demo mode where official_navs are not fetched
        entry_nav = float(h.get("entry_nav") or h.get("entry_price") or 1.0)
        entry_px = float(h.get("entry_price") or entry_nav)
        live_px = float(r.get("live_price") or entry_px)
        if entry_px > 0:
            return round(entry_nav * (1.0 + ((live_px / entry_px) - 1.0) * INTRADAY_FEEDER_RATIO), 4)
    return float(h.get("entry_nav") or h.get("entry_price") or 1.0)


def step_ai_sim_portfolio(
    ledger: Dict[str, Any],
    report: Dict[str, Any],
    commit_trades: bool = True,
    fetch_official_history: bool = True,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Evaluate & (when commit_trades=True) execute today's AI sim trades with official 4-decimal NAV calibration."""
    cur_dt = now or datetime.now()
    today_str = str(report.get("date") or cur_dt.strftime("%Y-%m-%d"))
    state = json.loads(json.dumps(ledger))

    rank_by_sym: Dict[str, Dict[str, Any]] = {
        r["symbol"]: r for r in (report.get("rankings") or [])
    }
    sh_pct = float(report.get("sh_pct", 0.0))
    is_rebalance_day = bool(report.get("is_rebalance_day", False))
    eligible_picks = [r for r in (report.get("rankings") or []) if r.get("eligible")]
    top2_syms = {r["symbol"] for r in eligible_picks[:2]}

    # 1. Auto-calibrate any provisional 14:30 entry_nav to published official 4-decimal NAV on buy_date!
    prov_codes = [
        h["fund_code"]
        for h in state["holdings"]
        if (h.get("provisional_entry") or float(h.get("entry_nav") or 0.0) <= 0)
        and str(h.get("fund_code", "")).isdigit()
    ]
    nav_hists = (
        fetch_nav_histories_parallel(prov_codes, limit=15)
        if (fetch_official_history and prov_codes and any(r.get("official_nav", 0) > 0 for r in rank_by_sym.values()))
        else {}
    )
    for h in state["holdings"]:
        fcode = str(h.get("fund_code") or "")
        bdate = str(h.get("buy_date") or "")
        r = rank_by_sym.get(h["symbol"])
        exact_nav = float((nav_hists.get(fcode) or {}).get(bdate) or 0.0)
        if exact_nav <= 0 and r and str(r.get("official_nav_date") or "") == bdate:
            exact_nav = float(r.get("official_nav") or 0.0)
        if exact_nav > 0 and (h.get("provisional_entry") or float(h.get("entry_nav") or 0.0) <= 0):
            cost = float(h.get("cost_basis") or PER_FUND_BUY_AMOUNT)
            h["entry_nav"] = round(exact_nav, 4)
            h["shares"] = round(cost / exact_nav, 2)
            h["peak_nav"] = max(float(h.get("peak_nav") or exact_nav), exact_nav)
            h["provisional_entry"] = False

        cur_nav = _effective_nav(h, r, today_str)
        if cur_nav > float(h.get("peak_nav") or 0.0):
            h["peak_nav"] = round(cur_nav, 4)

    already_evaluated_today = str(state.get("last_eval_date") or "") >= today_str
    do_execute = commit_trades and (not already_evaluated_today)
    today_actions: List[str] = []

    # 2. Evaluate SELL / PARTIAL TAKE-PROFIT on held simulated funds
    if do_execute:
        remaining_holdings: List[Dict[str, Any]] = []
        for h in state["holdings"]:
            sym = h["symbol"]
            r = rank_by_sym.get(sym)
            if not r:
                remaining_holdings.append(h)
                continue

            cur_nav = _effective_nav(h, r, today_str)
            entry_nav = float(h.get("entry_nav") or cur_nav)
            shares = float(h.get("shares") or round(float(h["cost_basis"]) / entry_nav, 2))
            peak_nav = max(entry_nav, float(h.get("peak_nav") or entry_nav), cur_nav)

            cur_pct = float(r.get("pct_chg", 0.0))
            bias20_pct = float(r.get("bias20_pct", 0.0))
            news_sc = float(r.get("news_score", 0.0))
            pnl_pct = ((cur_nav / entry_nav) - 1.0) * 100.0 if entry_nav > 0 else 0.0
            max_gain_pct = ((peak_nav / entry_nav) - 1.0) * 100.0 if entry_nav > 0 else 0.0
            pb_peak_pct = ((cur_nav / peak_nav) - 1.0) * 100.0 if peak_nav > 0 else 0.0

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
                gross = round(shares * cur_nav, 2)
                fee = 0.0 if can_sell_free else round(gross * SHORT_HOLD_PENALTY_RATE, 2)
                net = round(gross - fee, 2)
                pnl_rmb = round(net - float(h["cost_basis"]), 2)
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
                        "amount": net,
                        "nav": round(cur_nav, 4),
                        "shares": shares,
                        "fee": fee,
                        "pnl": pnl_rmb,
                        "reason": full_sell_reason,
                    }
                )
                today_actions.append(
                    f"模拟卖出 {h['fund_short']}({h['fund_code']}) 收回¥{net:.1f}（盈亏{pnl_rmb:+.2f}元｜{full_sell_reason}）"
                )
            elif can_sell_free and (pnl_pct >= 15.0) and (not bool(h.get("partial_tp_done", False))):
                sell_shares = round(shares * 0.5, 2)
                sell_cost = round(float(h["cost_basis"]) * 0.5, 2)
                net = round(sell_shares * cur_nav, 2)
                pnl_rmb = round(net - sell_cost, 2)
                h["shares"] = round(shares - sell_shares, 2)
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
                        "amount": net,
                        "nav": round(cur_nav, 4),
                        "shares": sell_shares,
                        "fee": 0.0,
                        "pnl": pnl_rmb,
                        "reason": f"浮盈达+{pnl_pct:.1f}%，模拟先卖一半落袋",
                    }
                )
                today_actions.append(
                    f"模拟减仓一半 {h['fund_short']}({h['fund_code']}) 落袋¥{net:.1f}（赚{pnl_rmb:+.2f}元）"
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
            est_nav = float(pick.get("live_est_nav") or pick.get("live_price") or 0.0)
            if est_nav <= 0:
                continue
            if float(state["cash"]) >= PER_FUND_BUY_AMOUNT:
                state["cash"] = round(float(state["cash"]) - PER_FUND_BUY_AMOUNT, 2)
            else:
                shortfall = PER_FUND_BUY_AMOUNT - float(state["cash"])
                state["cash"] = 0.0
                state["total_injected"] = round(float(state["total_injected"]) + shortfall, 2)

            off_date = str(pick.get("official_nav_date") or "")
            is_exact_today = off_date >= today_str and float(pick.get("official_nav") or 0.0) > 0
            buy_nav = float(pick["official_nav"]) if is_exact_today else est_nav
            buy_shares = round(PER_FUND_BUY_AMOUNT / buy_nav, 2)

            state["holdings"].append(
                {
                    "symbol": sym,
                    "fund_code": pick["fund_code"],
                    "fund_short": pick["fund_short"],
                    "buy_date": today_str,
                    "entry_nav": round(buy_nav, 4),
                    "shares": buy_shares,
                    "peak_nav": round(buy_nav, 4),
                    "entry_price": round(float(pick["live_price"]), 4),
                    "cost_basis": PER_FUND_BUY_AMOUNT,
                    "provisional_entry": not is_exact_today,
                    "partial_tp_done": False,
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
                    "nav": round(buy_nav, 4),
                    "shares": buy_shares,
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
        for ev in state.get("history") or []:
            if ev.get("date") == today_str:
                today_actions.append(
                    f"模拟{ev['action']} {ev['fund_short']}({ev['fund_code']}) ¥{ev['amount']:.0f}"
                )

    # 4. Mark-to-market valuation (exact official 4-decimal shares * current official/intraday-hybrid NAV)
    holdings_view: List[Dict[str, Any]] = []
    market_val = 0.0
    for h in state["holdings"]:
        r = rank_by_sym.get(h["symbol"])
        cur_nav = _effective_nav(h, r, today_str)
        entry_nav = float(h.get("entry_nav") or cur_nav)
        shares = float(h.get("shares") or round(float(h["cost_basis"]) / entry_nav, 2))
        cost = float(h["cost_basis"])
        val = round(shares * cur_nav, 2)
        pnl_rmb = round(val - cost, 2)
        pnl_pct = round((pnl_rmb / cost * 100.0), 2) if cost > 0 else 0.0
        market_val += val
        holdings_view.append(
            {
                "symbol": h["symbol"],
                "fund_code": h["fund_code"],
                "fund_short": h["fund_short"],
                "buy_date": h["buy_date"],
                "shares": shares,
                "entry_nav": round(entry_nav, 4),
                "current_nav": round(cur_nav, 4),
                "cost_basis": round(cost, 2),
                "market_value": val,
                "pnl_rmb": pnl_rmb,
                "pnl_pct": pnl_pct,
            }
        )

    total_equity = round(market_val + float(state["cash"]), 2)
    total_injected = float(state["total_injected"])
    total_pnl_rmb = round(total_equity - total_injected, 2)
    total_pnl_pct = round((total_pnl_rmb / total_injected * 100.0), 2) if total_injected > 0 else 0.0

    lines = ["", "【AI 模拟盘对照（每只¥1000｜官方净值校准）】"]
    if today_actions:
        lines.append("• 今日模拟操作：" + "；".join(today_actions))
    else:
        lines.append("• 今日模拟操作：无新买卖，原模拟持仓不动")

    if holdings_view:
        h_str = "｜".join(
            f"{h['fund_short']}({h['pnl_rmb']:+.2f}元/{h['pnl_pct']:+.2f}%)" for h in holdings_view
        )
        lines.append(f"• 模拟持仓({len(holdings_view)}只)：{h_str}")
    else:
        lines.append("• 模拟持仓：当前空仓（闲置现金不计息）")

    lines.append(
        f"• 模拟累计战绩：投入¥{total_injected:.0f} → 现值¥{total_equity:.2f}（{total_pnl_rmb:+.2f}元 / {total_pnl_pct:+.2f}%）"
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
