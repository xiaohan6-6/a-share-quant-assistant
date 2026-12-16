"""Cloud scheduled job runner for GitHub Actions.

Primary mode (`sector_fund_rotation`):
- Runs once every trading afternoon at ~14:30-14:38 BJ (`afternoon_fund`), right before
  Alipay / Tiantian Fund's 15:00 NAV cutoff.
- Automatically detects Chinese weekday public holidays via live SSE index quote date
  and skips silently when A-shares are closed.
- Sends ONE crisp mobile-HTML daily fund report showing:
  1. Funds to sell today (with 7-calendar-day 0% redemption fee protection).
  2. New funds to buy today (11-sector anti-trap top-2 rotation for <=2000 RMB).
  3. Live Top-5 hot sector snapshot.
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
from quant.sim_portfolio import load_sim_ledger, save_sim_ledger, step_ai_sim_portfolio

BJ_TZ = timezone(timedelta(hours=8))
STATE_FILE = Path(__file__).resolve().parent / ".cloud_state" / "cooldowns.json"
FUND_PUSH_DATE_FILE = Path(__file__).resolve().parent / ".cloud_state" / "last_fund_push.txt"
SIM_LEDGER_FILE = Path(__file__).resolve().parent / ".cloud_state" / "ai_sim_ledger.json"
PC_HEARTBEAT_TTL_SECONDS = 360  # 6 minutes


def load_cloud_config() -> dict:
    raw_secret = os.environ.get("PORTFOLIO_JSON", "").strip()
    if raw_secret:
        try:
            return json.loads(raw_secret)
        except Exception:
            pass
    local_priv = Path(__file__).resolve().parent / "data" / "local_portfolio.json"
    if local_priv.exists():
        return json.loads(local_priv.read_text(encoding="utf-8"))
    cfg_path = Path(__file__).resolve().parent / "cloud_portfolio.json"
    if cfg_path.exists():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    return {
        "mode": "sector_fund_rotation",
        "budget": 2000.0,
        "top_k": 2,
        "rebalance_days": 7,
        "rebalance_anchor": "2026-12-14",
        "anti_trap": True,
        "watchlist": [],
        "fund_holdings": [],
        "cash": 2000.0,
        "max_price": 15.0,
        "risk_style": "balanced",
        "positions": [],
    }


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
    acct = PaperTradingAccount(db_path=db_path, initial_capital=float(cfg.get("cash", 2000.0)))
    acct.set_cash(float(cfg.get("cash", 2000.0)))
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
            "monitor_mode": str(cfg.get("mode") or "sector_fund_rotation"),
            "rebalance_days": int(cfg.get("rebalance_days", 7)),
            "rebalance_anchor": str(cfg.get("rebalance_anchor") or "2026-12-14"),
        }
    )
    return acct, store, IntradayMonitorService(store=store, account=acct)


def _run_fund_briefing(
    cfg: dict,
    settings: dict,
    now_bj: datetime,
    dry_run: bool,
    ignore_holiday: bool,
    force_push: bool = False,
) -> None:
    today_str = now_bj.strftime("%Y-%m-%d")

    # Cross-slot & PC-vs-Cloud deduplication: never send two briefings on the same trading day
    if not force_push:
        env_last = os.environ.get("LAST_FUND_PUSH_DATE", "").strip()
        file_last = (
            FUND_PUSH_DATE_FILE.read_text(encoding="utf-8").strip()
            if FUND_PUSH_DATE_FILE.exists()
            else ""
        )
        if env_last == today_str or file_last == today_str:
            print(f"=== DAILY FUND BRIEFING ALREADY SENT TODAY ({today_str}) -> SKIPPED ===")
            return

    held_syms = [
        str(p["symbol"])
        for p in (cfg.get("positions") or [])
        if int(p.get("shares", 0)) > 0
    ]
    rep = evaluate_etf_rotation(
        symbols=cfg.get("watchlist") or None,
        lookback=int(cfg.get("lookback", 20)),
        rebalance_days=int(cfg.get("rebalance_days", 7)),
        top_k=int(cfg.get("top_k", 2)),
        budget=float(cfg.get("budget", 2000.0)),
        anti_trap=bool(cfg.get("anti_trap", True)),
        anchor_date=str(cfg.get("rebalance_anchor") or "2026-12-14"),
        held_symbols=held_syms,
        fund_holdings=cfg.get("fund_holdings") or [],
        source="live",
        refresh=True,
        now=now_bj,
    )

    sh_qdate = rep.get("sh_quote_date", "")
    # Auto-skip Chinese public holidays when scheduled on a weekday (14:30 BJ quote date stays previous trading day)
    if (not ignore_holiday) and sh_qdate and sh_qdate != today_str and now_bj.hour >= 10:
        print(f"=== MARKET HOLIDAY SKIPPED (today={today_str}, latest SSE quote={sh_qdate}) ===")
        return

    # Track 2: Independent AI simulated fund portfolio (¥1,000 per recommended fund, 0% idle cash yield)
    sim_ledger = load_sim_ledger(path=SIM_LEDGER_FILE, raw_json=os.environ.get("AI_SIM_LEDGER", ""))
    sim_res = step_ai_sim_portfolio(sim_ledger, rep, commit_trades=not dry_run, now=now_bj)
    final_content = rep["content"] + "\n" + sim_res["summary_block"]

    print("=== DAILY 14:30 FUND BRIEFING (11-SECTOR + AI SIM TRACK) ===")
    print(
        f"Time={rep['checked_at']} BJ | Cycle={rep['day_in_cycle']}/{rep['rebalance_days']} | "
        f"Sell={len(rep['sell_actions'])} | Buy={len(rep['buy_actions'])} | "
        f"AI_Sim={sim_res['total_pnl_pct']:+.2f}%"
    )
    print(rep["title"])
    print(final_content)
    if not dry_run:
        res = dispatch_notification(rep["title"], final_content, settings)
        FUND_PUSH_DATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        FUND_PUSH_DATE_FILE.write_text(today_str, encoding="utf-8")
        save_sim_ledger(sim_res["ledger"], SIM_LEDGER_FILE)
        print("PUSH:", res)
    else:
        print("PUSH: DRY-RUN (would push daily fund report)")


def main() -> None:
    parser = argparse.ArgumentParser(description="GitHub Actions 云端定时基金/量化推送任务")
    parser.add_argument(
        "task",
        choices=["afternoon_fund", "premarket", "intraday", "tail", "postmarket"],
    )
    parser.add_argument("--dry-run", action="store_true", help="仅打印不发邮件")
    parser.add_argument("--ignore-heartbeat", action="store_true", help="忽略本机在线状态强制云端巡检")
    parser.add_argument("--ignore-hours", action="store_true", help="忽略交易时段/节假日检查")
    parser.add_argument("--force-push", action="store_true", help="强制推送一次简报")
    args = parser.parse_args()

    cfg = load_cloud_config()
    now_bj = datetime.now(BJ_TZ).replace(tzinfo=None)
    today_str = now_bj.strftime("%Y-%m-%d")
    max_price = float(cfg.get("max_price", 15.0))
    run_mode = str(cfg.get("mode") or "sector_fund_rotation")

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

        if args.task == "afternoon_fund":
            _run_fund_briefing(
                cfg,
                settings,
                now_bj,
                dry_run=args.dry_run,
                ignore_holiday=args.ignore_hours,
                force_push=args.force_push,
            )

        elif args.task == "premarket":
            if run_mode in ("etf_rotation", "sector_fund_rotation"):
                _run_fund_briefing(cfg, settings, now_bj, dry_run=args.dry_run, ignore_holiday=True)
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
            for p in snap["pushed_now"]:
                print("  PUSHED:", p["title"], "->", p["channels"])

        elif args.task == "postmarket":
            if run_mode in ("etf_rotation", "sector_fund_rotation"):
                _run_fund_briefing(cfg, settings, now_bj, dry_run=args.dry_run, ignore_holiday=args.ignore_hours)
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
