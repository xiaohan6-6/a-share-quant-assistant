"""Multi-channel free notification engine + SQLite settings/alert log storage.

Supported free channels:
1. PushPlus (pushplus.plus): Free 200 WeChat pushes/day.
2. ServerChan (sct.ftqq.com): Free 5 WeChat pushes/day.
3. QQ Email SMTP (smtp.qq.com:465): Free instant QQ & WeChat QQ-mail alerts.
4. DingTalk / Feishu / WeCom Group Bot Webhook: Unlimited free alerts.
5. Windows Desktop Beep Sound (winsound): Audible local PC alert.
"""

from contextlib import contextmanager
from datetime import datetime
from email.header import Header
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
import html as html_lib
import json
from pathlib import Path
import smtplib
import sqlite3
from typing import Any, Dict, Iterator, List, Optional

import requests

from config import PAPER_DB_PATH

DEFAULT_MONITOR_SETTINGS: Dict[str, Any] = {
    "pushplus_token": "",
    "serverchan_key": "",
    "qq_email": "",
    "qq_auth_code": "",
    "receiver_email": "",
    "webhook_url": "",
    "enable_desktop_sound": True,
    "poll_seconds": 15,
    "actionable_only": True,
    "enable_premarket_push": True,
    "last_premarket_date": "",
    "enable_postmarket_push": True,
    "last_postmarket_date": "",
    "index_drop_alert_pct": -2.0,
    "index_surge_alert_pct": 2.0,
    "pre_warn_buffer_pct": 1.5,
    "stock_surge_alert_pct": 6.0,
    "stock_drop_alert_pct": -5.0,
    "cooldown_minutes": 45,
    "only_trading_hours": True,
    "risk_style": "balanced",
    "monitor_mode": "stock",
    "rebalance_days": 10,
    "rebalance_anchor": "2026-12-14",
}


class MonitorStore:
    """SQLite persistence for intraday monitor settings and pushed alert logs."""

    def __init__(self, db_path: Path = PAPER_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS monitor_settings (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alert_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    alert_key TEXT NOT NULL,
                    level TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    name TEXT NOT NULL,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    channels TEXT DEFAULT ''
                )
                """
            )

    def get_settings(self) -> Dict[str, Any]:
        merged = dict(DEFAULT_MONITOR_SETTINGS)
        with self._connect() as conn:
            row = conn.execute("SELECT payload FROM monitor_settings WHERE id = 1").fetchone()
        if row and row["payload"]:
            try:
                saved = json.loads(row["payload"])
                if isinstance(saved, dict):
                    merged.update(saved)
            except json.JSONDecodeError:
                pass
        return merged

    def save_settings(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        current = self.get_settings()
        for k, v in updates.items():
            if k in DEFAULT_MONITOR_SETTINGS:
                current[k] = v
        # Normalize numeric & bool types
        current["poll_seconds"] = max(10, min(600, int(current["poll_seconds"])))
        current["cooldown_minutes"] = max(1, min(240, int(current["cooldown_minutes"])))
        current["index_drop_alert_pct"] = float(current["index_drop_alert_pct"])
        current["index_surge_alert_pct"] = float(current["index_surge_alert_pct"])
        current["pre_warn_buffer_pct"] = max(0.3, float(current["pre_warn_buffer_pct"]))
        current["stock_surge_alert_pct"] = float(current["stock_surge_alert_pct"])
        current["stock_drop_alert_pct"] = float(current["stock_drop_alert_pct"])
        current["rebalance_days"] = max(1, min(60, int(current.get("rebalance_days", 10))))
        current["monitor_mode"] = str(current.get("monitor_mode") or "stock")
        current["rebalance_anchor"] = str(current.get("rebalance_anchor") or "2026-12-14")
        current["enable_desktop_sound"] = bool(current["enable_desktop_sound"])
        current["only_trading_hours"] = bool(current["only_trading_hours"])
        current["actionable_only"] = bool(current.get("actionable_only", True))
        current["enable_premarket_push"] = bool(current.get("enable_premarket_push", True))
        current["last_premarket_date"] = str(current.get("last_premarket_date", ""))
        current["enable_postmarket_push"] = bool(current.get("enable_postmarket_push", True))
        current["last_postmarket_date"] = str(current.get("last_postmarket_date", ""))

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO monitor_settings (id, payload, updated_at)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET payload = excluded.payload, updated_at = excluded.updated_at
                """,
                (json.dumps(current, ensure_ascii=False), now),
            )
        return current

    def add_alert_log(
        self,
        alert_key: str,
        level: str,
        symbol: str,
        name: str,
        title: str,
        message: str,
        channels: str,
    ) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO alert_logs (created_at, alert_key, level, symbol, name, title, message, channels)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now, alert_key, level, symbol, name, title, message, channels),
            )

    def get_alert_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM alert_logs ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [dict(r) for r in rows]

    def clear_alert_logs(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM alert_logs")


def _send_pushplus(token: str, title: str, content: str) -> str:
    url = "https://www.pushplus.plus/send"
    payload = {
        "token": token.strip(),
        "title": title,
        "content": content.replace("\n", "<br/>"),
        "template": "html",
    }
    resp = requests.post(url, json=payload, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") == 200:
        return "ok"
    raise RuntimeError(f"PushPlus返回错误: {data.get('msg') or data}")


def _send_serverchan(send_key: str, title: str, content: str) -> str:
    url = f"https://sctapi.ftqq.com/{send_key.strip()}.send"
    resp = requests.post(url, data={"title": title, "desp": content}, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") == 0:
        return "ok"
    raise RuntimeError(f"Server酱返回错误: {data.get('message') or data}")


def _build_mobile_html(content: str) -> str:
    """Render clean, spacious HTML paragraphs so WeChat/QQ Mail never collapses line breaks."""
    blocks: List[str] = []
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            blocks.append('<div style="height:10px;"></div>')
        elif line.startswith("【") and line.endswith("】"):
            blocks.append(
                f'<div style="font-weight:700;color:#111827;margin:6px 0 4px 0;font-size:15px;">'
                f"{html_lib.escape(line)}</div>"
            )
        else:
            blocks.append(
                f'<div style="color:#374151;line-height:1.75;font-size:14px;margin:2px 0;">'
                f"{html_lib.escape(line)}</div>"
            )
    inner = "".join(blocks)
    return (
        '<div style="font-family:-apple-system,BlinkMacSystemFont,Segoe UI,PingFang SC,Microsoft YaHei,sans-serif;'
        'max-width:560px;padding:12px 4px;">'
        f"{inner}</div>"
    )


def _send_qq_email(sender: str, auth_code: str, receiver: str, title: str, content: str) -> str:
    to_addr = (receiver or sender).strip()
    msg = MIMEMultipart("alternative")
    msg["From"] = sender.strip()
    msg["To"] = to_addr
    msg["Subject"] = Header(title, "utf-8")
    msg.attach(MIMEText(content, "plain", "utf-8"))
    msg.attach(MIMEText(_build_mobile_html(content), "html", "utf-8"))
    with smtplib.SMTP_SSL("smtp.qq.com", 465, timeout=12) as server:
        server.login(sender.strip(), auth_code.strip())
        server.sendmail(sender.strip(), [to_addr], msg.as_string())
    return "ok"


def _send_webhook(url: str, title: str, content: str) -> str:
    u = url.strip()
    text_body = f"【{title}】\n{content}"
    if "feishu.cn" in u or "larksuite.com" in u:
        payload = {"msg_type": "text", "content": {"text": text_body}}
    elif "dingtalk.com" in u:
        payload = {"msgtype": "text", "text": {"content": text_body}}
    else:
        # WeCom / generic webhook
        payload = {"msgtype": "text", "text": {"content": text_body}}
    resp = requests.post(u, json=payload, timeout=10)
    resp.raise_for_status()
    return "ok"


def _play_desktop_sound() -> str:
    try:
        import winsound

        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        return "ok"
    except Exception:
        return "skipped"


def dispatch_notification(
    title: str,
    content: str,
    settings: Dict[str, Any],
) -> Dict[str, Any]:
    """Send alert across every configured channel and report per-channel outcomes."""
    results: Dict[str, str] = {}

    if settings.get("pushplus_token", "").strip():
        try:
            results["微信(PushPlus)"] = _send_pushplus(settings["pushplus_token"], title, content)
        except Exception as exc:
            results["微信(PushPlus)"] = f"失败: {exc}"

    if settings.get("serverchan_key", "").strip():
        try:
            results["微信(Server酱)"] = _send_serverchan(settings["serverchan_key"], title, content)
        except Exception as exc:
            results["微信(Server酱)"] = f"失败: {exc}"

    if settings.get("qq_email", "").strip() and settings.get("qq_auth_code", "").strip():
        try:
            results["QQ邮箱"] = _send_qq_email(
                settings["qq_email"],
                settings["qq_auth_code"],
                settings.get("receiver_email", ""),
                title,
                content,
            )
        except Exception as exc:
            results["QQ邮箱"] = f"失败: {exc}"

    if settings.get("webhook_url", "").strip():
        try:
            results["群机器人"] = _send_webhook(settings["webhook_url"], title, content)
        except Exception as exc:
            results["群机器人"] = f"失败: {exc}"

    if settings.get("enable_desktop_sound", True):
        results["电脑提示音"] = _play_desktop_sound()

    sent_ok = [k for k, v in results.items() if v == "ok"]
    return {
        "results": results,
        "sent_ok": sent_ok,
        "summary": "、".join(sent_ok) if sent_ok else "仅网页记录(未配置手机推送通道)",
    }
