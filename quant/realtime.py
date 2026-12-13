"""Real-time intraday A-share & index quote fetcher (Tencent primary, Eastmoney fallback).

Fetches live price, open, high, low, prev_close, pct_chg, volume, and timestamp
for both A-share stocks/ETFs and major market indices (SSE, SZSE, ChiNext, CSI300).
"""

from datetime import datetime, time as dtime
from typing import Dict, Iterable, List, Optional, Tuple

import requests

from quant.data.universe import get_asset_meta, infer_exchange, normalize_symbol

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}

# Major A-share market indices tracked alongside stocks
INDEX_SPECS: List[Tuple[str, str, str]] = [
    ("sh000001", "000001.SH", "上证指数"),
    ("sz399001", "399001.SZ", "深证成指"),
    ("sz399006", "399006.SZ", "创业板指"),
    ("sh510300", "510300", "沪深300ETF"),
]


def to_tencent_code(symbol: str) -> str:
    s = symbol.strip().lower()
    if s.startswith(("sh", "sz", "bj")) and len(s) == 8:
        return s
    if s.endswith(".sh"):
        return "sh" + s[:-3]
    if s.endswith(".sz"):
        return "sz" + s[:-3]
    code = normalize_symbol(symbol)
    ex = infer_exchange(code).lower()
    return f"{ex}{code}"


def is_a_share_trading_time(now: Optional[datetime] = None) -> Tuple[bool, str]:
    """Return (in_trading_session, session_label) for China A-share market hours."""
    dt = now or datetime.now()
    if dt.weekday() >= 5:
        return False, "周末休市"
    t = dt.time()
    if dtime(9, 15) <= t < dtime(9, 30):
        return True, "集合竞价"
    if dtime(9, 30) <= t <= dtime(11, 30):
        return True, "上午盘中交易"
    if dtime(11, 30) < t < dtime(13, 0):
        return False, "午间休市"
    if dtime(13, 0) <= t < dtime(14, 40):
        return True, "下午盘中交易"
    if dtime(14, 40) <= t <= dtime(15, 0):
        return True, "尾盘确认时段"
    return False, "盘后休市"


def is_tail_confirm_window(now: Optional[datetime] = None) -> bool:
    """14:40 - 14:58 A-share tail confirmation window (reduces intraday false breaks)."""
    dt = now or datetime.now()
    if dt.weekday() >= 5:
        return False
    return dtime(14, 40) <= dt.time() <= dtime(14, 58)


def parse_tencent_snapshot(raw_text: str) -> Dict[str, Dict[str, object]]:
    """Parse qt.gtimg.cn semicolon-delimited snapshot payload."""
    results: Dict[str, Dict[str, object]] = {}
    for line in raw_text.strip().splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        left, right = line.split("=", 1)
        qcode = left.replace("v_", "").strip().lower()
        body = right.strip().strip(";").strip('"')
        parts = body.split("~")
        if len(parts) < 38:
            continue
        try:
            name = parts[1].strip()
            code = parts[2].strip()
            price = float(parts[3] or 0)
            prev_close = float(parts[4] or 0)
            open_px = float(parts[5] or 0)
            volume = float(parts[6] or 0)
            pct_chg = float(parts[32] or 0)
            high_px = float(parts[33] or price)
            low_px = float(parts[34] or price)
            amount_wan = float(parts[37] or 0)
            ts_raw = parts[30].strip() if len(parts) > 30 else ""
            if len(ts_raw) >= 14:
                quote_time = f"{ts_raw[0:4]}-{ts_raw[4:6]}-{ts_raw[6:8]} {ts_raw[8:10]}:{ts_raw[10:12]}:{ts_raw[12:14]}"
            else:
                quote_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            if price <= 0 and prev_close > 0:
                price = prev_close

            key = qcode if qcode in ("sh000001", "sz399001", "sz399006") else normalize_symbol(code)
            results[key] = {
                "symbol": key,
                "qcode": qcode,
                "name": name or get_asset_meta(key).name,
                "price": round(price, 3),
                "prev_close": round(prev_close, 3),
                "open": round(open_px, 3),
                "high": round(high_px, 3),
                "low": round(low_px, 3),
                "pct_chg": round(pct_chg, 2),
                "volume": volume,
                "amount_wan": round(amount_wan, 2),
                "quote_time": quote_time,
                "source": "live(tencent-rt)",
            }
        except (ValueError, IndexError):
            continue
    return results


def fetch_realtime_quotes(
    symbols: Iterable[str],
    include_indices: bool = True,
    timeout: float = 6.0,
) -> Dict[str, Dict[str, object]]:
    """Fetch real-time quotes for all given symbols + major A-share indices in one request."""
    qcodes: List[str] = []
    if include_indices:
        qcodes.extend(spec[0] for spec in INDEX_SPECS)
    for s in symbols:
        qc = to_tencent_code(s)
        if qc not in qcodes:
            qcodes.append(qc)
    if not qcodes:
        return {}

    # Primary: Tencent fast real-time snapshot
    try:
        url = "https://qt.gtimg.cn/q=" + ",".join(qcodes)
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        resp.encoding = "gbk"
        parsed = parse_tencent_snapshot(resp.text)
        if parsed:
            return parsed
    except Exception:
        pass

    # Fallback: Eastmoney real-time ulist snapshot
    try:
        secids = []
        for qc in qcodes:
            m = "1" if qc.startswith("sh") else "0"
            secids.append(f"{m}.{qc[2:]}")
        url = "https://push2.eastmoney.com/api/qt/ulist.np/get"
        params = {
            "fltt": "2",
            "invt": "2",
            "fields": "f2,f3,f5,f6,f12,f13,f14,f15,f16,f17,f18",
            "secids": ",".join(secids),
        }
        resp = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        diffs = ((resp.json() or {}).get("data") or {}).get("diff") or []
        out: Dict[str, Dict[str, object]] = {}
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for d in diffs:
            code = str(d.get("f12", ""))
            mkt = str(d.get("f13", "0"))
            qcode = ("sh" if mkt == "1" else "sz") + code
            key = qcode if qcode in ("sh000001", "sz399001", "sz399006") else normalize_symbol(code)
            price = float(d.get("f2") or 0)
            prev_close = float(d.get("f18") or 0)
            if price <= 0 and prev_close > 0:
                price = prev_close
            out[key] = {
                "symbol": key,
                "qcode": qcode,
                "name": str(d.get("f14") or get_asset_meta(key).name),
                "price": round(price, 3),
                "prev_close": round(prev_close, 3),
                "open": round(float(d.get("f17") or price), 3),
                "high": round(float(d.get("f15") or price), 3),
                "low": round(float(d.get("f16") or price), 3),
                "pct_chg": round(float(d.get("f3") or 0), 2),
                "volume": float(d.get("f5") or 0),
                "amount_wan": round(float(d.get("f6") or 0) / 10000.0, 2),
                "quote_time": now_str,
                "source": "live(eastmoney-rt)",
            }
        return out
    except Exception:
        return {}
