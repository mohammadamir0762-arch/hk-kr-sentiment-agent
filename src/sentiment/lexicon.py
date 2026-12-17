"""Zero-cost multilingual (Korean / Chinese-Cantonese / English) retail-finance lexicon.

Used (a) on *every* post so mention counts and coverage never depend on API
budget, and (b) as the full fallback engine when no LLM key is present.
Includes retail slang (떡상, 가즈아, 抄底, 割韭菜, to the moon...).
"""
from __future__ import annotations

import math
import re

POSITIVE = {
    # Korean
    "상승": 1, "급등": 2, "폭등": 2, "매수": 1, "호재": 2, "반등": 1, "신고가": 2, "돌파": 1, "떡상": 2,
    "가즈아": 2, "가자": 1, "상한가": 2, "흑자": 1, "실적개선": 2, "어닝서프라이즈": 2, "저평가": 1,
    "목표가상향": 2, "상향": 1, "수혜": 1, "강세": 1, "오른다": 1, "오름": 1, "불기둥": 2, "줍줍": 1,
    "매집": 1, "기대": 1, "최고": 1, "좋다": 1, "좋네": 1, "축하": 1, "익절": 1, "양봉": 1, "외인매수": 1,
    # Chinese (simplified + traditional + Cantonese slang)
    "上涨": 1, "上漲": 1, "大涨": 2, "大漲": 2, "涨": 1, "漲": 1, "升": 1, "飙升": 2, "飆升": 2, "利好": 2,
    "看好": 1, "买入": 1, "買入": 1, "增持": 1, "突破": 1, "新高": 2, "反弹": 1, "反彈": 1, "抄底": 1,
    "牛": 1, "强势": 1, "強勢": 1, "超预期": 2, "超預期": 2, "回购": 1, "回購": 1, "上调": 1, "上調": 1,
    "盈利": 1, "派息": 1, "加仓": 1, "加倉": 1, "炒起": 1, "撈底": 1, "好消息": 1, "跑赢": 1, "跑贏": 1,
    # English
    "bullish": 2, "buy": 1, "upgrade": 2, "upgraded": 2, "beat": 1, "beats": 1, "surge": 2, "surges": 2,
    "rally": 1, "rallies": 1, "record": 1, "outperform": 2, "strong": 1, "growth": 1, "gain": 1, "gains": 1,
    "rebound": 1, "breakout": 2, "moon": 2, "undervalued": 1, "raise": 1, "raised": 1, "jump": 1, "jumps": 1,
    "soar": 2, "soars": 2, "positive": 1, "accumulate": 1, "long": 1, "higher": 1, "buyback": 1,
}
NEGATIVE = {
    # Korean
    "하락": 1, "급락": 2, "폭락": 2, "매도": 1, "악재": 2, "손절": 2, "떡락": 2, "하한가": 2, "적자": 1,
    "어닝쇼크": 2, "고평가": 1, "목표가하향": 2, "하향": 1, "약세": 1, "물렸": 2, "물림": 2, "망했": 2,
    "망함": 2, "개미털기": 1, "탈출": 1, "내린다": 1, "내림": 1, "음봉": 1, "공매도": 1, "외인매도": 1,
    "최악": 2, "실망": 1, "우려": 1, "리스크": 1, "보바": 1, "한강": 2, "설거지": 2, "존버": 1,
    # Chinese
    "下跌": 1, "大跌": 2, "暴跌": 2, "跌": 1, "利空": 2, "利淡": 2, "看淡": 1, "卖出": 1, "賣出": 1, "沽": 1,
    "减持": 1, "減持": 1, "新低": 2, "割肉": 2, "割韭菜": 2, "熊": 1, "弱势": 1, "弱勢": 1, "不及预期": 2,
    "不及預期": 2, "下调": 1, "下調": 1, "亏损": 1, "虧損": 1, "罚款": 1, "罰款": 1, "调查": 1, "調查": 1,
    "监管": 1, "監管": 1, "爆煲": 2, "蝕": 1, "坐艇": 2, "跑输": 1, "跑輸": 1, "坏消息": 1,
    # English
    "bearish": 2, "sell": 1, "downgrade": 2, "downgraded": 2, "miss": 1, "misses": 1, "plunge": 2,
    "plunges": 2, "crash": 2, "drop": 1, "drops": 1, "fall": 1, "falls": 1, "weak": 1, "loss": 1,
    "losses": 1, "underperform": 2, "lawsuit": 1, "probe": 1, "fined": 1,
    "slump": 2, "risk": 1, "overvalued": 1, "short": 1, "lower": 1, "warning": 1, "tumble": 2, "tumbles": 2,
}
NEGATORS = ["not", "no", "never", "안 ", "못 ", "않", "不", "没", "沒", "未", "唔", "冇"]

_EN_TOKEN = re.compile(r"[a-z]+")


def score_text(text: str) -> tuple[float, int]:
    """Return (score in [-1, 1], number of lexicon hits)."""
    if not text:
        return 0.0, 0
    low = text.lower()
    pos = neg = 0.0
    hits = 0
    en_tokens = _EN_TOKEN.findall(low)
    en_set = {}
    for i, tok in enumerate(en_tokens):
        en_set.setdefault(tok, []).append(i)

    def negated_en(idx: int) -> bool:
        return any(en_tokens[j] in {"not", "no", "never", "isn"} for j in range(max(0, idx - 3), idx))

    for lex, sign in ((POSITIVE, 1), (NEGATIVE, -1)):
        for word, w in lex.items():
            if word.isascii():
                for idx in en_set.get(word, []):
                    s = -sign if negated_en(idx) else sign
                    pos, neg = (pos + w, neg) if s > 0 else (pos, neg + w)
                    hits += 1
            else:
                start = 0
                while (k := low.find(word, start)) != -1:
                    window = low[max(0, k - 3):k + len(word) + 3]
                    s = -sign if any(n in window for n in NEGATORS if not n.isascii()) else sign
                    pos, neg = (pos + w, neg) if s > 0 else (pos, neg + w)
                    hits += 1
                    start = k + len(word)
    if hits == 0:
        return 0.0, 0
    raw = (pos - neg) / (pos + neg)
    confidence = 1 - math.exp(-hits / 2)       # more evidence -> closer to the raw polarity
    # emoji / laughter cues common on Naver & LIHKG
    if "🚀" in text or "📈" in text:
        raw = min(1.0, raw + 0.2)
    if "📉" in text or "😭" in text:
        raw = max(-1.0, raw - 0.2)
    return round(raw * confidence, 4), hits
