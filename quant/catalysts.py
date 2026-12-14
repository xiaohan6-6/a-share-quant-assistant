"""Real-time A-share official announcements & news catalyst analysis engine (0 AI Token).

Data sources (free, public):
1. Eastmoney Official Exchange Announcements (SSE / SZSE / BSE filings).
2. Sina Finance Stock-Specific Real-Time News Feed.

Produces transparent, rule-based bullish/bearish catalyst scores and hard risk vetoes
(e.g., regulatory investigation, delisting risk, major shareholder reduction, judicial freeze).
"""

from datetime import datetime, timedelta
import re
from typing import Any, Dict, List, Optional, Tuple

from bs4 import BeautifulSoup
import requests

from quant.data.universe import get_asset_meta, infer_exchange, is_etf_symbol, normalize_symbol

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}

# Severe bearish official filings -> triggers hard BUY veto if within recent 30 days
SEVERE_BEARISH_RULES: List[Tuple[str, str, float]] = [
    (r"立案调查|证监会立案|涉嫌违法违规", "监管立案调查", -25.0),
    (r"退市风险|终止上市|被实施.*ST|退市整理", "退市/ST风险", -25.0),
    (r"财务造假|行政处罚|市场禁入", "重大违规处罚", -22.0),
    (r"业绩预亏|预计亏损|首亏|续亏|由盈转亏", "业绩预亏", -16.0),
    (r"控股股东.*减持|实际控制人.*减持|大股东.*减持|持股5%以上.*减持", "大股东减持", -15.0),
    (r"司法冻结|轮候冻结|被冻结|强制平仓|债务违约|破产重整", "股份冻结/债务违约", -15.0),
    (r"停牌核查|违规担保|资金占用", "停牌核查/违规担保", -16.0),
]

# Moderate bearish signals -> score penalty & warning
MODERATE_BEARISH_RULES: List[Tuple[str, str, float]] = [
    (r"拟减持|减持股份|减持计划|减持进展|减持结果", "股东减持", -8.0),
    (r"业绩预减|业绩下滑|同比下降|业绩快报.*下降|下修业绩", "业绩承压", -8.0),
    (r"问询函|关注函|警示函|监管函|通报批评|监管措施", "监管问询/警示", -8.0),
    (r"重大诉讼|仲裁事项|担保逾期|商誉减值|计提.*减值", "诉讼/减值风险", -6.0),
    (r"提供担保|对外担保|质押", "担保/质押事项", -3.0),
]

# Substantive bullish catalysts -> score bonus
BULLISH_RULES: List[Tuple[str, str, float]] = [
    (r"业绩预增|净利润.*增长|净利.*大增|扭亏为盈|同比扭亏", "业绩预增/扭亏", 9.0),
    (r"拟回购|回购股份|回购公司股份|回购进展", "公司回购", 6.0),
    (r"控股股东.*增持|大股东.*增持|增持计划|拟增持|高管增持", "股东/高管增持", 7.0),
    (r"重大合同|中标|签署.*战略合作|获批|取得.*注册证|新药", "大单/业务突破", 6.0),
    (r"权益分派|现金分红|派发现金红利|特别分红", "现金分红", 4.0),
    (r"股权激励|员工持股计划", "股权激励", 4.0),
    (r"沪股通.*净买入|深股通.*净买入|北向资金.*净买入|机构.*净买入|主力.*净流入", "主力/外资净买入", 5.0),
]


def fetch_eastmoney_announcements(
    symbol: str,
    page_size: int = 10,
    timeout: float = 6.0,
) -> List[Dict[str, str]]:
    """Fetch recent official SSE/SZSE exchange announcements for a stock."""
    code = normalize_symbol(symbol)
    url = "https://np-anotice-stock.eastmoney.com/api/security/ann"
    params = {
        "sr": -1,
        "page_size": page_size,
        "page_index": 1,
        "ann_type": "A",
        "stock_list": code,
        "f_node": "0",
        "s_node": "0",
    }
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        items = ((resp.json() or {}).get("data") or {}).get("list") or []
    except Exception:
        return []

    out: List[Dict[str, str]] = []
    for it in items:
        title = str(it.get("title") or "").strip()
        date_str = str(it.get("notice_date") or "")[:10]
        art_code = str(it.get("art_code") or "")
        link = f"https://data.eastmoney.com/notices/detail/{code}/{art_code}.html" if art_code else ""
        if title:
            out.append({"date": date_str, "title": title, "source": "交易所公告", "url": link})
    return out


def fetch_sina_stock_news(
    symbol: str,
    stock_name: str = "",
    limit: int = 8,
    timeout: float = 6.0,
) -> List[Dict[str, str]]:
    """Fetch recent stock-tagged news headlines from Sina Finance."""
    code = normalize_symbol(symbol)
    ex = infer_exchange(code).lower()
    url = f"https://vip.stock.finance.sina.com.cn/corp/go.php/vCB_AllNewsStock/symbol/{ex}{code}.phtml"
    try:
        resp = requests.get(
            url,
            headers={**HEADERS, "Referer": "https://finance.sina.com.cn/"},
            timeout=timeout,
        )
        resp.raise_for_status()
        resp.encoding = "gb18030"
        soup = BeautifulSoup(resp.text, "html.parser")
        box = soup.select_one(".datelist")
        if not box:
            return []
        # Extract date + link pairs from .datelist text/anchors
        raw_html = str(box)
        dates = re.findall(r"(\d{4}-\d{2}-\d{2})", raw_html)
        anchors = box.find_all("a")
    except Exception:
        return []

    out: List[Dict[str, str]] = []
    clean_name = stock_name.replace("*ST", "").replace("ST", "").strip()
    for idx, a in enumerate(anchors[: limit * 2]):
        title = a.get_text(strip=True)
        href = str(a.get("href") or "")
        date_str = dates[idx] if idx < len(dates) else ""
        if not title:
            continue
        # Skip news whose headline explicitly starts with a *different* company name (e.g., "国安达：...")
        if clean_name:
            if "：" in title and clean_name not in title.split("：", 1)[0]:
                continue
            if ":" in title and clean_name not in title.split(":", 1)[0]:
                continue
            # Avoid partial-name collision like "中安科技" when stock is "中安科"
            if f"{clean_name}技" in title and f"{clean_name}(" not in title and f"{clean_name}涨" not in title:
                continue
        out.append({"date": date_str, "title": title, "source": "财经快讯", "url": href})
        if len(out) >= limit:
            break
    return out


def classify_text_catalyst(
    title: str,
    date_str: str = "",
    is_official: bool = True,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Score a single announcement or news headline with recency decay."""
    cur = now or datetime.now()
    days_ago = 15
    if date_str:
        try:
            dt = datetime.strptime(date_str[:10], "%Y-%m-%d")
            days_ago = max(0, (cur - dt).days)
        except ValueError:
            pass

    # Time decay: recent <=14d full weight, 15-35d 0.7x, 36-75d 0.35x, >75d 0.15x
    if days_ago <= 14:
        decay = 1.0
    elif days_ago <= 35:
        decay = 0.7
    elif days_ago <= 75:
        decay = 0.35
    else:
        decay = 0.15

    # Severe bearish check
    for pattern, label, pts in SEVERE_BEARISH_RULES:
        if re.search(pattern, title):
            veto = bool(is_official and days_ago <= 30)
            return {
                "sentiment": "重大利空",
                "tag": label,
                "score": round(pts * decay, 1),
                "veto": veto,
                "days_ago": days_ago,
            }

    # Moderate bearish check
    for pattern, label, pts in MODERATE_BEARISH_RULES:
        if re.search(pattern, title):
            return {
                "sentiment": "偏空警示",
                "tag": label,
                "score": round(pts * decay, 1),
                "veto": False,
                "days_ago": days_ago,
            }

    # Bullish check
    for pattern, label, pts in BULLISH_RULES:
        if re.search(pattern, title):
            return {
                "sentiment": "利好催化",
                "tag": label,
                "score": round(pts * decay, 1),
                "veto": False,
                "days_ago": days_ago,
            }

    return {"sentiment": "中性", "tag": "常规信息", "score": 0.0, "veto": False, "days_ago": days_ago}


def analyze_stock_catalysts(
    symbol: str,
    stock_name: str = "",
    include_news: bool = True,
    announcements_override: Optional[List[Dict[str, str]]] = None,
    news_override: Optional[List[Dict[str, str]]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Fetch & score official announcements + news for one A-share stock."""
    code = normalize_symbol(symbol)
    name = stock_name or get_asset_meta(code).name
    if is_etf_symbol(code) and announcements_override is None and news_override is None:
        return {
            "symbol": code,
            "name": name,
            "catalyst_score": 0.0,
            "sentiment_label": "指数ETF·免个股排雷",
            "veto_buy": False,
            "veto_reason": "",
            "bull_tags": [],
            "bear_tags": [],
            "highlights": ["场内指数ETF分散持仓，无单个上市公司公告暴雷风险"],
            "items": [],
            "strategy_adjustment": compute_catalyst_strategy_adjustment(0.0, False),
        }
    anns = (
        announcements_override
        if announcements_override is not None
        else fetch_eastmoney_announcements(code, page_size=8)
    )
    news = (
        news_override
        if news_override is not None
        else (fetch_sina_stock_news(code, stock_name=name, limit=6) if include_news else [])
    )

    total_score = 0.0
    veto_buy = False
    veto_reasons: List[str] = []
    bull_tags: List[str] = []
    bear_tags: List[str] = []
    scored_items: List[Dict[str, Any]] = []

    for item in anns:
        res = classify_text_catalyst(item["title"], item.get("date", ""), is_official=True, now=now)
        total_score += res["score"]
        if res["veto"]:
            veto_buy = True
            veto_reasons.append(f"{item.get('date', '')} {res['tag']}（{item['title'][:28]}）")
        if res["score"] > 0 and res["tag"] not in bull_tags:
            bull_tags.append(res["tag"])
        elif res["score"] < 0 and res["tag"] not in bear_tags:
            bear_tags.append(res["tag"])
        scored_items.append({**item, **res})

    for item in news:
        res = classify_text_catalyst(item["title"], item.get("date", ""), is_official=False, now=now)
        # Weight secondary news at 0.7x compared to official filings
        adj_score = round(res["score"] * 0.7, 1)
        total_score += adj_score
        if adj_score > 0 and res["tag"] not in bull_tags:
            bull_tags.append(res["tag"])
        elif adj_score < 0 and res["tag"] not in bear_tags:
            bear_tags.append(res["tag"])
        scored_items.append({**item, **res, "score": adj_score})

    clamped = round(max(-25.0, min(12.0, total_score)), 1)
    if veto_buy or clamped <= -12.0:
        sentiment_label = "重大利空排雷"
    elif clamped <= -3.0:
        sentiment_label = "偏空警示"
    elif clamped >= 6.0:
        sentiment_label = "利好催化"
    elif clamped >= 2.0:
        sentiment_label = "温和偏多"
    else:
        sentiment_label = "消息面中性"

    highlights: List[str] = []
    if veto_buy:
        highlights.append("一票否决排雷：" + "；".join(veto_reasons[:2]))
    if bull_tags:
        highlights.append("利好因素：" + "、".join(bull_tags[:3]))
    if bear_tags:
        highlights.append("风险提示：" + "、".join(bear_tags[:3]))
    if not highlights:
        highlights.append("近期无重大利好或利空公告")

    # Sort items: non-neutral first, then newest date
    scored_items.sort(key=lambda x: (0 if x["score"] != 0 else 1, -(len(x.get("date", ""))), x.get("date", "")), reverse=False)
    # Better sort: impactful items first, newest first within same priority
    scored_items.sort(key=lambda x: (abs(x["score"]) > 0, x.get("date", "")), reverse=True)

    return {
        "symbol": code,
        "name": name,
        "catalyst_score": clamped,
        "sentiment_label": sentiment_label,
        "veto_buy": veto_buy,
        "veto_reason": "；".join(veto_reasons[:2]),
        "bull_tags": bull_tags[:4],
        "bear_tags": bear_tags[:4],
        "highlights": highlights,
        "items": scored_items[:10],
        "strategy_adjustment": compute_catalyst_strategy_adjustment(clamped, veto_buy, bull_tags, bear_tags),
    }


def compute_catalyst_strategy_adjustment(
    catalyst_score: float,
    veto_buy: bool,
    bull_tags: Optional[List[str]] = None,
    bear_tags: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Automatically adapt trading strategy parameters based on real-world catalysts.

    Returns multipliers/overrides for:
    - hard_stop_mult: <1 tightens stop-loss, >1 gives bullish trend breathing room
    - atr_stop_mult_scale: adjusts ATR trailing stop tightness
    - take_profit_scale: lowers target to lock gains on bearish bias, widens on bullish catalysts
    - position_scale: scales target weight up/down according to news quality
    - force_exit_if_held: immediately triggers defensive sell on severe negative filings
    - strict_ma20_exit: exits immediately upon breaking MA20 when bearish warnings exist
    - min_buy_score_delta: slightly favors catalyst-backed uptrends
    """
    if veto_buy or catalyst_score <= -12.0:
        return {
            "mode": "排雷避险模式",
            "hard_stop_mult": 0.50,
            "atr_stop_mult_scale": 0.65,
            "take_profit_scale": 0.70,
            "position_scale": 0.0,
            "force_exit_if_held": True,
            "strict_ma20_exit": True,
            "min_buy_score_delta": 99.0,
            "action_note": "触发重大利空：系统已自动禁买、若持仓立即建议卖出避险（止损收紧至半幅）。",
        }
    if catalyst_score <= -3.0:
        tags = "、".join((bear_tags or [])[:2]) or "偏空公告"
        return {
            "mode": "防御收紧模式",
            "hard_stop_mult": 0.75,
            "atr_stop_mult_scale": 0.80,
            "take_profit_scale": 0.85,
            "position_scale": 0.55,
            "force_exit_if_held": False,
            "strict_ma20_exit": True,
            "min_buy_score_delta": 5.0,
            "action_note": f"检测到偏空消息({tags})：系统已自动将止损收紧25%、仓位上限压至55%、止盈适度下移（反弹落袋为主）。",
        }
    if catalyst_score >= 6.0:
        tags = "、".join((bull_tags or [])[:2]) or "实质利好"
        return {
            "mode": "利好增强模式",
            "hard_stop_mult": 1.05,
            "atr_stop_mult_scale": 1.15,
            "take_profit_scale": 1.20,
            "position_scale": 1.15,
            "force_exit_if_held": False,
            "strict_ma20_exit": False,
            "min_buy_score_delta": -3.0,
            "action_note": f"检测到实质利好({tags})：系统已自动放宽移动止损与止盈目标(+20%)、优先配仓以吃足主升浪。",
        }
    if catalyst_score >= 2.0:
        return {
            "mode": "温和偏多模式",
            "hard_stop_mult": 1.00,
            "atr_stop_mult_scale": 1.05,
            "take_profit_scale": 1.08,
            "position_scale": 1.05,
            "force_exit_if_held": False,
            "strict_ma20_exit": False,
            "min_buy_score_delta": -1.0,
            "action_note": "消息面温和偏多：系统保持标准止损并略微放大止盈空间(+8%)。",
        }
    return {
        "mode": "标准平衡模式",
        "hard_stop_mult": 1.0,
        "atr_stop_mult_scale": 1.0,
        "take_profit_scale": 1.0,
        "position_scale": 1.0,
        "force_exit_if_held": False,
        "strict_ma20_exit": False,
        "min_buy_score_delta": 0.0,
        "action_note": "消息面中性平稳：按标准量化趋势与风控纪律执行。",
    }
