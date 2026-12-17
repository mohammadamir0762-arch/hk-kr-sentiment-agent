"""Synthetic social posts + news for `--demo` runs (no API keys needed).

Prices are REAL (Yahoo). Posts are fake but realistic: right language per
source, crowd mood that *chases past returns* (like real retail) plus noise.
They never peek at future prices, so demo backtests are not flattered.
The report is watermarked DEMO DATA.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Settings

BULL = {
    "naver": ["{k} 가즈아 🚀 내일 상승 간다", "{k} 외인매수 들어온다 줍줍", "{k} 저평가 구간, 매수 기회", "{k} 실적개선 호재 나왔네",
              "{k} 반등 시작이다 존버 승리"],
    "telegram_ko": ["[리포트] {k} 목표가상향, 실적개선 기대", "{k} 수혜 기대감에 강세", "{k} 신고가 돌파 시도"],
    "moomoo": ["${k}$ bottom is near, accumulating here", "${k}$ 看好，抄底了", "${k}$ breakout coming, bullish 🚀",
               "${k}$ 回購+超預期業績，買入"],
    "telegram_zh": ["{k} 获机构增持，股价上涨", "{k} 业绩超预期，利好", "{k} 大涨，创新高"],
    "news": ["{k} shares rally after analysts upgrade outlook", "{k} beats estimates, raises guidance",
             "{k} announces buyback as growth accelerates"],
}
BEAR = {
    "naver": ["{k} 또 떡락 손절했다", "{k} 물렸다 한강 간다", "{k} 악재 터졌네 매도", "{k} 설거지 당했음 ㅠ", "{k} 공매도 들어온다 하락"],
    "telegram_ko": ["[속보] {k} 목표가하향, 실적 우려", "{k} 외인매도 지속, 약세", "{k} 어닝쇼크 우려"],
    "moomoo": ["${k}$ too weak, selling here", "${k}$ 利淡，割肉了", "${k}$ bearish, more downside", "${k}$ 坐艇中，唔好再買"],
    "telegram_zh": ["{k} 遭减持，股价下跌", "{k} 监管调查，利空", "{k} 大跌，创新低"],
    "news": ["{k} shares fall as regulator opens probe", "{k} misses estimates, cuts outlook",
             "{k} downgraded on weak demand"],
}
NEUTRAL = {
    "naver": ["{k} 내일 어떻게 될까요?", "{k} 오늘 거래량 보통이네", "{k} 관망 중"],
    "telegram_ko": ["{k} 공시 정리", "{k} 장 마감 시황"],
    "moomoo": ["${k}$ what do you think about earnings?", "${k}$ 等業績先", "${k}$ holding, no change"],
    "telegram_zh": ["{k} 今日成交额概览", "{k} 公告摘要"],
    "news": ["{k} to report quarterly results next month", "{k} holds annual shareholder meeting"],
}


def _pick(rng, mood: float, bank: str, k: str) -> tuple[str, float]:
    r = rng.random()
    p_bull = 0.33 + 0.5 * mood
    p_bear = 0.33 - 0.5 * mood
    if r < p_bull:
        return rng.choice(BULL[bank]).format(k=k), 1
    if r < p_bull + max(p_bear, 0.05):
        return rng.choice(BEAR[bank]).format(k=k), -1
    return rng.choice(NEUTRAL[bank]).format(k=k), 0


def make_demo(settings: Settings, prices: dict[str, pd.DataFrame], seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    now = pd.Timestamp.now(tz="UTC")
    start_soc = now - pd.Timedelta(days=settings["lookback_days"])
    start_news = now - pd.Timedelta(days=settings["news_history_days"])
    posts, news = [], []
    for t in settings.all_tickers:
        px = prices.get(t.symbol)
        if px is None:
            continue
        ex = settings.exchanges[t.exchange]
        k = t.keywords[0]
        ret5 = np.log(px["close"]).diff(5)
        base = rng.uniform(15, 80) if t.exchange == "KRX" else rng.uniform(6, 30)
        hours = pd.date_range(start_news.floor("h"), now.floor("h"), freq="h", tz="UTC")
        for h in hours:
            past = ret5[px["close_utc"] < h]
            mood = float(np.tanh((past.iloc[-1] if len(past) else 0) * 12)) * 0.6 + rng.normal(0, 0.15)
            mood = float(np.clip(mood, -0.6, 0.6))
            if h >= start_soc:
                lam = base / 24 * (1.8 if 0 <= (h.hour + 8) % 24 <= 16 else 0.6) * (1 + 0.8 * abs(mood))
                for src in ex.social_sources:
                    for _ in range(rng.poisson(lam * (0.35 if src == "telegram" else 1.0))):
                        bank = src if src != "telegram" else ("telegram_ko" if t.exchange == "KRX" else "telegram_zh")
                        text, _s = _pick(rng, mood, bank, k)
                        posts.append({
                            "source": "demo", "demo_source": src, "exchange": t.exchange, "symbol": t.symbol,
                            "post_id": f"{t.symbol}-{len(posts)}",
                            "created_utc": h + pd.Timedelta(minutes=int(rng.integers(0, 60))),
                            "text": text, "author": f"user{rng.integers(1e5)}",
                            "author_followers": int(rng.lognormal(9, 1)) if src == "telegram" else None,
                            "likes": int(rng.poisson(3)), "dislikes": int(rng.poisson(0.5)),
                            "replies": int(rng.poisson(1)),
                            "views": int(rng.lognormal(6, 1)) if src != "moomoo" else 0,
                            "verified_holder": bool(src == "naver" and rng.random() < 0.3), "url": None,
                        })
            if rng.random() < 0.06:
                text, _s = _pick(rng, mood, "news", t.name)
                news.append({"symbol": t.symbol, "exchange": t.exchange, "id": f"demo-{len(news)}",
                             "url": f"https://example.com/demo/{t.symbol}/{len(news)}", "title": text,
                             "published": h.isoformat(), "text": text, "highlights": []})
    return posts, news
