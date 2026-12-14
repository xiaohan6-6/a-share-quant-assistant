"""Zero-idle-memory Windows Task Scheduler runner for the daily 14:32 fund briefing.

Invoked once per weekday at 14:32 BJ by Task Scheduler (`AShareDailyFund1432`).
- Runs for ~8 seconds and exits immediately (0 MB RAM outside 14:32).
- Auto-skips weekends and Chinese public holidays (detected via SSE quote date).
- Auto-deduplicates with GitHub Actions via `LAST_FUND_PUSH_DATE` so you ALWAYS get
  exactly ONE crisp report per trading day, even if GitHub cron delays or drops.
"""

from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from config import DATA_DIR
from quant.etf_rotation_live import evaluate_etf_rotation
from quant.notifier import MonitorStore, dispatch_notification

LOG_PATH = DATA_DIR / "daily_fund_local.log"
STATE_FILE = DATA_DIR / "last_fund_push.txt"


def log(msg: str) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {msg}\n")


def _github_already_pushed_today(today_str: str) -> bool:
    if not shutil.which("gh"):
        return False
    try:
        r = subprocess.run(
            [
                "gh",
                "variable",
                "get",
                "LAST_FUND_PUSH_DATE",
                "-R",
                "xiaohan6-6/a-share-quant-assistant",
            ],
            capture_output=True,
            text=True,
            timeout=6,
        )
        if r.returncode == 0 and r.stdout.strip() == today_str:
            return True
    except Exception:
        pass
    return False


def _mark_pushed_today(today_str: str) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(today_str, encoding="utf-8")
    if shutil.which("gh"):
        try:
            subprocess.run(
                [
                    "gh",
                    "variable",
                    "set",
                    "LAST_FUND_PUSH_DATE",
                    "--body",
                    today_str,
                    "-R",
                    "xiaohan6-6/a-share-quant-assistant",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
        except Exception:
            pass


def main() -> None:
    now = datetime.now()
    today_str = now.strftime("%Y-%m-%d")
    if now.weekday() >= 5:
        log("Weekend skipped.")
        return

    if STATE_FILE.exists() and STATE_FILE.read_text(encoding="utf-8").strip() == today_str:
        log(f"Already pushed locally on {today_str}; skipping duplicate.")
        return

    if _github_already_pushed_today(today_str):
        log(f"GitHub already pushed on {today_str}; skipping duplicate.")
        STATE_FILE.write_text(today_str, encoding="utf-8")
        return

    cfg_path = BASE_DIR / "cloud_portfolio.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    rep = evaluate_etf_rotation(
        symbols=cfg.get("watchlist") or None,
        lookback=int(cfg.get("lookback", 20)),
        rebalance_days=int(cfg.get("rebalance_days", 7)),
        top_k=int(cfg.get("top_k", 2)),
        budget=float(cfg.get("budget", 2000.0)),
        anti_trap=bool(cfg.get("anti_trap", True)),
        anchor_date=str(cfg.get("rebalance_anchor") or "2026-12-14"),
        fund_holdings=cfg.get("fund_holdings") or [],
        source="live",
        refresh=True,
        now=now,
    )

    sh_qdate = rep.get("sh_quote_date", "")
    if sh_qdate and sh_qdate != today_str and now.hour >= 10:
        log(f"Market holiday detected (today={today_str}, SSE={sh_qdate}); skipped.")
        return

    store = MonitorStore()
    settings = store.get_settings()
    res = dispatch_notification(rep["title"], rep["content"], settings)
    _mark_pushed_today(today_str)
    log(f"Pushed daily 14:32 fund report: {rep['title']} -> {res['summary']}")


if __name__ == "__main__":
    main()
