"""Free real-time A-share macro & 11-sector news catalyst engine (0 AI Token).

Data sources (public, real-time):
1. Eastmoney 7x24 Finance Fast News API.
2. Sina Finance 7x24 Live Feed API.

Maps breaking headlines onto our 11 core fund sectors + macro A-share sentiment:
- Blocks buying a sector hit by sudden bearish catalysts (sanctions, dump, selloff, regulatory blow).
- Issues an early "不对劲提前撤退" warning when a held sector is hit by negative news + intraday drop.
- Gives a modest tie-breaker boost to uptrending sectors backed by real bullish policy/industry catalysts.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}

# Tightened topic keywords (matched ONLY against headline lead / first 65 chars to eliminate false positives)
SECTOR_KEYWORDS: Dict[str, str] = {
    "512480": r"半导体|芯片|光刻机|晶圆|集成电路|存储芯片|封测|国产芯片|GPU",
    "515880": r"算力|光模块|CPO|光通信|通信设备|人工智能|AI芯片|AI算力|大模型|数据中心|液冷|AI服务器",
    "159928": r"大消费|促消费|消费补贴|以旧换新|白酒|食品饮料|乳业|社零|商贸零售|免税店|消费股|餐饮消费",
    "512010": r"医药|创新药|医疗|医保|集采|生物医药|CXO|临床试验|获批上市|医疗器械",
    "512660": r"军工|国防|航天|商业航天|无人机|卫星互联网|大飞机|低空经济|军舰",
    "512400": r"有色金属|铜价|铜产量|电解铝|稀土|锂矿|碳酸锂|钴价|镍价|钨价|黄金矿业",
    "516160": r"新能源|光伏|储能|锂电池|固态电池|风电|新能源汽车|电动车|充电桩|绿电",
    "512880": r"券商|证券公司|资本市场|并购重组|两融余额|A股成交额|IPO|印花税|证监会",
    "510880": r"红利指数|高股息|现金分红|央企估值|市值管理|国有大行|公用事业|电力股|煤炭股",
    "518880": r"黄金|金价|现货黄金|COMEX黄金|央行购金|金饰",
    "513100": r"纳斯达克|纳指|美股科技|标普500|英伟达|苹果公司|微软|特斯拉|美联储",
}

MACRO_KEYWORDS = r"A股|沪指|上证|创业板|央行|降准|降息|LPR|社融|GDP|CPI|PMI|关税|财政|政策|汇率|人民币"

STRONG_BEAR_PATTERNS: List[Tuple[str, str, float]] = [
    (r"出口管制|制裁|实体清单|禁令|加征关税|贸易摩擦|反倾销", "出口管制/关税利空", -5.5),
    (r"暴跌|重挫|闪崩|急挫|跌近[12]\d%|大跌超|遭遇抛售|全线跳水|抛压", "板块急挫抛售", -4.5),
    (r"集采.*大幅降价|价格战|产能过剩|需求担忧|需求疲软|盈利警告|业绩暴雷", "景气/价格利空", -4.0),
    (r"加息|鹰派|收紧流动性|监管严查|停牌核查|下调评级", "流动性/监管偏空", -3.5),
]

MILD_BEAR_PATTERNS: List[Tuple[str, str, float]] = [
    (r"回调|走低|承压|下滑|不及预期|减持|流出|回落|分歧", "短线承压", -1.8),
]

STRONG_BULL_PATTERNS: List[Tuple[str, str, float]] = [
    (r"降准|降息|财政刺激|重磅利好|消费补贴|以旧换新加码|大基金|政策大力支持", "重磅政策利好", 4.5),
    (r"暴涨|大涨超|掀涨停潮|集体飙升|创历史新高|量价齐升|资金大幅净流入", "资金强势拉升", 3.5),
    (r"订单爆发|业绩大增|净利大增|供不应求|涨价潮|获批|重大突破|超预期", "景气/业绩催化", 3.5),
]

MILD_BULL_PATTERNS: List[Tuple[str, str, float]] = [
    (r"回暖|走强|拉升|增长|上调评级|利好|支持|推进|扩张|净买入", "消息温和偏多", 1.5),
]


def _get_json_resilient(url: str, params: dict, timeout: float = 7.0) -> dict:
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        return resp.json() or {}
    except Exception:
        with requests.Session() as sess:
            sess.trust_env = False
            resp = sess.get(url, params=params, headers=HEADERS, timeout=timeout)
            resp.raise_for_status()
            return resp.json() or {}


def fetch_live_finance_headlines(limit_each: int = 45) -> List[Dict[str, str]]:
    """Fetch latest live 7x24 finance headlines from Eastmoney and Sina."""
    headlines: List[Dict[str, str]] = []
    seen: set[str] = set()

    # 1. Eastmoney 7x24 finance fast news
    try:
        j = _get_json_resilient(
            "https://np-listapi.eastmoney.com/comm/web/getFastNewsList",
            params={
                "client": "web",
                "biz": "web_724",
                "fastColumn": "102",
                "sortEnd": "",
                "pageSize": limit_each,
                "req_trace": "1",
            },
        )
        for it in (j.get("data") or {}).get("fastNewsList") or []:
            txt = str(it.get("title") or it.get("summary") or "").strip()
            ts = str(it.get("showTime") or "")
            key = txt[:28]
            if txt and key not in seen:
                seen.add(key)
                headlines.append({"time": ts, "text": txt, "source": "东方财富7×24"})
    except Exception:
        pass

    # 2. Sina Finance 7x24 live feed
    try:
        j2 = _get_json_resilient(
            "https://zhibo.sina.com.cn/api/zhibo/feed",
            params={
                "page": 1,
                "page_size": limit_each,
                "zhibo_id": 152,
                "tag_id": 0,
                "dire": "f",
                "dpc": 1,
            },
        )
        items2 = (((j2.get("result") or {}).get("data") or {}).get("feed") or {}).get("list") or []
        for it in items2:
            raw = str(it.get("rich_text") or "").strip()
            txt = re.sub(r"<[^>]+>", "", raw).strip()
            ts = str(it.get("create_time") or "")
            key = txt[:28]
            if txt and key not in seen:
                seen.add(key)
                headlines.append({"time": ts, "text": txt, "source": "新浪财经7×24"})
    except Exception:
        pass

    return headlines


def _score_headline_sentiment(text: str) -> Tuple[float, str]:
    """Return (sentiment_score, short_tag) for a single finance headline."""
    for pat, tag, pts in STRONG_BEAR_PATTERNS:
        if re.search(pat, text):
            return pts, tag
    for pat, tag, pts in STRONG_BULL_PATTERNS:
        if re.search(pat, text):
            return pts, tag
    for pat, tag, pts in MILD_BEAR_PATTERNS:
        if re.search(pat, text):
            return pts, tag
    for pat, tag, pts in MILD_BULL_PATTERNS:
        if re.search(pat, text):
            return pts, tag
    return 0.0, ""


def analyze_sector_catalysts(
    symbols: Optional[List[str]] = None,
    headlines_override: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Analyze live macro & per-sector bullish/bearish news catalysts."""
    headlines = headlines_override if headlines_override is not None else fetch_live_finance_headlines()
    target_syms = list(symbols or SECTOR_KEYWORDS.keys())

    macro_score = 0.0
    macro_hits: List[Dict[str, Any]] = []
    sector_map: Dict[str, Dict[str, Any]] = {}

    for sym in target_syms:
        sector_map[sym] = {
            "symbol": sym,
            "score": 0.0,
            "label": "消息平稳",
            "veto_buy": False,
            "early_exit_warn": False,
            "tags": [],
            "top_headline": "",
            "hits": [],
        }

    for h in headlines:
        txt = str(h.get("text") or "")
        if not txt:
            continue
        # Match ONLY on the actual headline/topic lead (bracketed title or first 65 chars)
        # so buried passing mentions in multi-topic digests never cause false alerts!
        m_title = re.match(r"^【([^】]{2,60})】", txt)
        lead_text = m_title.group(1) if m_title else txt[:65]
        pts, tag = _score_headline_sentiment(lead_text)
        if pts == 0.0:
            continue

        if re.search(MACRO_KEYWORDS, lead_text):
            macro_score += pts * 0.5
            macro_hits.append({"text": lead_text[:64], "score": pts, "tag": tag, "time": h.get("time", "")})

        for sym in target_syms:
            kw = SECTOR_KEYWORDS.get(sym)
            if kw and re.search(kw, lead_text):
                rec = sector_map[sym]
                rec["score"] += pts
                if tag and tag not in rec["tags"]:
                    rec["tags"].append(tag)
                rec["hits"].append({"text": lead_text[:64], "score": pts, "tag": tag, "time": h.get("time", "")})

    # Finalize per-sector classifications
    for sym, rec in sector_map.items():
        sc = round(max(-10.0, min(10.0, float(rec["score"]))), 1)
        rec["score"] = sc
        hits = sorted(rec["hits"], key=lambda x: abs(x["score"]), reverse=True)
        rec["hits"] = hits[:3]
        if hits:
            rec["top_headline"] = hits[0]["text"]
        if sc <= -4.5:
            rec["label"] = "重大利空·回避"
            rec["veto_buy"] = True
            rec["early_exit_warn"] = True
        elif sc <= -2.0:
            rec["label"] = "消息偏空·不买"
            rec["veto_buy"] = True
            rec["early_exit_warn"] = False
        elif sc >= 3.5:
            rec["label"] = "利好催化"
        elif sc >= 1.5:
            rec["label"] = "温和偏多"
        else:
            rec["label"] = "消息平稳"

    macro_score = round(max(-10.0, min(10.0, macro_score)), 1)
    if macro_score <= -4.5:
        macro_label = "大盘消息偏空·高度防守"
    elif macro_score <= -2.0:
        macro_label = "大盘消息偏谨慎"
    elif macro_score >= 3.5:
        macro_label = "大盘政策/消息偏暖"
    else:
        macro_label = "大盘消息平稳"

    macro_hits.sort(key=lambda x: abs(x["score"]), reverse=True)
    return {
        "headline_count": len(headlines),
        "macro_score": macro_score,
        "macro_label": macro_label,
        "macro_top": macro_hits[0]["text"] if macro_hits else "",
        "sectors": sector_map,
    }


if __name__ == "__main__":
    res = analyze_sector_catalysts()
    print(f"HEADLINES={res['headline_count']} | MACRO={res['macro_label']} ({res['macro_score']:+.1f})")
    if res["macro_top"]:
        print("MACRO_TOP:", res["macro_top"])
    for s, info in res["sectors"].items():
        if info["score"] != 0:
            print(f"  {s}: {info['label']} ({info['score']:+.1f}) | {info['top_headline']}")
