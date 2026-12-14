"""Cloud scheduled job runner for GitHub Actions (09:05 premarket / 5-min intraday / 15:15 postmarket).

Seamless PC-Priority Failover:
- During intraday 5-min checks, inspects PC_HEARTBEAT (set by local PC monitor every 3 min).
- If PC_HEARTBEAT was updated within the last 6 minutes, local 15s PC monitor has priority
  and GitHub stays silent to prevent duplicate alerts.
- When PC is off or monitor is closed, GitHub automatically takes over every 5 minutes
  with persistent 45-minute cooldown deduplication (.cloud_state/cooldowns.json).
"""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
import time

from quant.etf_rotation_live import evaluate_etf_rotation
from quant.monitor import IntradayMonitorService
from quant.notifier import MonitorStore, dispatch_notification
from quant.paper_trade import PaperTradingAccount
from quant.screener import scan_market_opportunities

BJ_TZ = timezone(timedelta(hours=8))
STATE_FILE = Path(__file__).resolve().parent / ".cloud_state" / "cooldowns.json"
PC_HEARTBEAT_TTL_SECONDS = 360  # 6 minutes


def load_cloud_config() -> dict:
    cfg_path = Path(__file__).resolve().parent / "cloud_portfolio.json"
    if cfg_path.exists():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    return {"watchlist": ["600654"], "cash": 5000.0, "max_price": 15.0, "risk_style": "balanced", "positions": []}


def is_local_pc_active() -> tuple[bool, int]:
    """Return (pc_is_active, age_seconds) from GitHub PC_HEARTBEAT variable."""
    raw = os.environ.get("PC_HEARTBEAT", "").strip()
    if not raw or not raw.isdigit():
        return False, -1
    age = int(time.time()) - int(raw)
    return (0 <= age <= PC_HEARTBEAT_TTL_SECONDS), age


def load_cooldowns(today_str: str) -> dict[str, datetime]:
    if not STATE_FILE.exists():
        return {}
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if data.get("date") != today_str:
            return {}
        out: dict[str, datetime] = {}
        for k, ts in (data.get("sent") or {}).items():
            out[k] = datetime.fromisoformat(ts)
        return out
    except Exception:
        return {}


def save_cooldowns(today_str: str, sent_map: dict[str, datetime]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "date": today_str,
        "sent": {k: v.isoformat() for k, v in sent_map.items()},
    }
    STATE_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_temp_services(cfg: dict, db_path: Path):
    acct = PaperTradingAccount(db_path=db_path, initial_capital=float(cfg.get("cash", 5000.0)))
    acct.set_cash(float(cfg.get("cash", 5000.0)))
    acct.set_watchlist(cfg.get("watchlist") or [])
    for pos in cfg.get("positions") or []:
        if int(pos.get("shares", 0)) > 0 and float(pos.get("avg_cost", 0)) > 0:
            acct.upsert_position(
                symbol=str(pos["symbol"]),
                shares=int(pos["shares"]),
                avg_cost=float(pos["avg_cost"]),
            )

    store = MonitorStore(db_path=db_path)
    store.save_settings(
        {
            "qq_email": os.environ.get("QQ_EMAIL", "").strip(),
            "qq_auth_code": os.environ.get("QQ_AUTH_CODE", "").strip(),
            "receiver_email": os.environ.get("RECEIVER_EMAIL", "").strip(),
            "webhook_url": os.environ.get("WEBHOOK_URL", "").strip(),
            "enable_desktop_sound": False,
            "actionable_only": True,
            "only_trading_hours": False,
            "enable_premarket_push": False,
            "enable_postmarket_push": False,
            "cooldown_minutes": 45,
            "risk_style": cfg.get("risk_style", "balanced"),
            "monitor_mode": str(cfg.get("mode") or "stock"),
            "rebalance_days": int(cfg.get("rebalance_days", 10)),
            "rebalance_anchor": str(cfg.get("rebalance_anchor") or "2026-12-14"),
        }
    )
    return acct, store, IntradayMonitorService(store=store, account=acct)


def main() -> None:
    parser = argparse.ArgumentParser(description="GitHub Actions 云端定时量化推送任务")
    parser.add_argument("task", choices=["premarket", "intraday", "tail", "postmarket"])
    parser.add_argument("--dry-run", action="store_true", help="仅打印不发邮件")
    parser.add_argument("--ignore-heartbeat", action="store_true", help="忽略本机在线状态强制云端巡检")
    parser.add_argument("--ignore-hours", action="store_true", help="忽略交易时段检查")
    parser.add_argument("--force-push", action="store_true", help="即使非两周调仓日也强制发送一次ETF轮动简报")
    args = parser.parse_args()

    cfg = load_cloud_config()
    now_bj = datetime.now(BJ_TZ).replace(tzinfo=None)
    today_str = now_bj.strftime("%Y-%m-%d")
    max_price = float(cfg.get("max_price", 15.0))
    run_mode = str(cfg.get("mode") or "stock")

    if args.task == "intraday" and not args.ignore_hours:
        from quant.realtime import is_a_share_trading_time

        in_sess, label = is_a_share_trading_time(now_bj)
        if not in_sess:
            print(f"=== CLOUD INTRADAY SKIPPED ({now_bj.strftime('%H:%M:%S')} BJ: {label}) ===")
            return

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "cloud_quant.db"
        acct, store, mon = build_temp_services(cfg, db_path)
        settings = store.get_settings()

        if args.task == "premarket":
            if run_mode == "etf_rotation":
                held_syms = [
                    str(p["symbol"])
                    for p in (cfg.get("positions") or [])
                    if int(p.get("shares", 0)) > 0
                ]
                rep = evaluate_etf_rotation(
                    symbols=cfg.get("watchlist"),
                    rebalance_days=int(cfg.get("rebalance_days", 10)),
                    anchor_date=str(cfg.get("rebalance_anchor") or "2026-12-14"),
                    held_symbols=held_syms,
                    source="live",
                    refresh=True,
                    now=now_bj,
                )
                print("=== PREMARKET (5-ETF BIWEEKLY ROTATION) ===")
                print(
                    f"Cycle Day {rep['day_in_cycle']}/{rep['rebalance_days']} | "
                    f"is_rebalance_day={rep['is_rebalance_day']} | "
                    f"empty_entry_ready={rep['empty_entry_ready']} | held_broken={len(rep['held_broken'])}"
                )
                print(rep["title"])
                print(rep["content"])
                should_push = (
                    rep["is_rebalance_day"]
                    or rep["empty_entry_ready"]
                    or bool(rep["held_broken"])
                    or args.force_push
                )
                if should_push and not args.dry_run:
                    res = dispatch_notification(rep["title"], rep["content"], settings)
                    print("PUSH:", res)
                elif should_push and args.dry_run:
                    print("PUSH: DRY-RUN (would push today)")
                else:
                    print("PUSH: SKIPPED (quiet non-rebalance day)")
            else:
                plan = mon.generate_premarket_plan(push=not args.dry_run, now=now_bj)
                print("=== PREMARKET ===")
                print(plan["title"])
                print(plan["content"])
                print("PUSH:", plan.get("pushed"))

        elif args.task in ("intraday", "tail"):
            if not args.ignore_heartbeat:
                pc_active, age = is_local_pc_active()
                if pc_active:
                    print(f"=== CLOUD YIELD TO LOCAL PC (PC heartbeat {age}s ago <= {PC_HEARTBEAT_TTL_SECONDS}s) ===")
                    return

            mon._last_sent = load_cooldowns(today_str)
            check_dt = now_bj.replace(hour=14, minute=45, second=0) if args.task == "tail" else now_bj
            if args.dry_run:
                store.save_settings({"qq_email": "", "qq_auth_code": "", "webhook_url": ""})
            snap = mon.run_once(force_push=False, now=check_dt)
            save_cooldowns(today_str, mon._last_sent)

            print(f"=== CLOUD {args.task.upper()} ({now_bj.strftime('%H:%M:%S')} BJ) ===")
            print("Market:", snap["market_mood"], "| Pushed:", len(snap["pushed_now"]))
            for st in snap["stocks"]:
                print(
                    f"  {st['name']}({st['symbol']}): {st['price']:.2f} ({st['pct_chg']:+.2f}%) | "
                    f"stop={st['stop_loss']:.2f} tp={st['take_profit']:.2f} [{st['status_badge']}]"
                )
            for p in snap["pushed_now"]:
                print("  PUSHED:", p["title"], "->", p["channels"])

        elif args.task == "postmarket":
            if run_mode == "etf_rotation":
                held_syms = [
                    str(p["symbol"])
                    for p in (cfg.get("positions") or [])
                    if int(p.get("shares", 0)) > 0
                ]
                rep = evaluate_etf_rotation(
                    symbols=cfg.get("watchlist"),
                    rebalance_days=int(cfg.get("rebalance_days", 10)),
                    anchor_date=str(cfg.get("rebalance_anchor") or "2026-12-14"),
                    held_symbols=held_syms,
                    source="live",
                    refresh=True,
                    now=now_bj,
                )
                print("=== POSTMARKET (5-ETF RISK CHECK) ===")
                print(
                    f"Cycle Day {rep['day_in_cycle']}/{rep['rebalance_days']} | "
                    f"empty_entry_ready={rep['empty_entry_ready']} | held_broken={len(rep['held_broken'])}"
                )
                print(rep["title"])
                print(rep["content"])
                should_push = bool(rep["held_broken"]) or rep["empty_entry_ready"] or args.force_push
                if should_push and not args.dry_run:
                    res = dispatch_notification(rep["title"], rep["content"], settings)
                    print("PUSH:", res)
                elif should_push and args.dry_run:
                    print("PUSH: DRY-RUN (would push today)")
                else:
                    print("PUSH: SKIPPED (no held ETF broke MA20)")
            else:
                rev = mon.generate_postmarket_review(push=False, now=now_bj)
                scr = scan_market_opportunities(top_n=3, max_price=max_price, source="live", account=acct)
                extra_lines = []
                if scr["top_picks"]:
                    picks_str = "、".join(
                        f"{p['name']}({p['symbol']} {p['price']:.2f}元/{p['final_score']:.0f}分)"
                        for p in scr["top_picks"][:3]
                    )
                    extra_lines.append(f"• 全市场≤{max_price:.0f}元强股：{picks_str}")
                else:
                    extra_lines.append(f"• 全市场≤{max_price:.0f}元今日无达标强股，以防守为主")

                final_content = rev["content"] + "\n" + "\n".join(extra_lines)
                print("=== POSTMARKET ===")
                print(rev["title"])
                print(final_content)
                if not args.dry_run:
                    res = dispatch_notification(rev["title"], final_content, settings)
                    print("PUSH:", res)


if __name__ == "__main__":
    main()
