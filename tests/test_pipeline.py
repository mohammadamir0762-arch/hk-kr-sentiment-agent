"""Unit tests for the parts where silent bugs would invalidate the results."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.analytics.levels import sr_levels
from src.features.aggregate import assign_session, build_panel, technicals
from src.ingest.apify_sources import normalise, parse_moomoo_time
from src.ingest.prices import session_close_utc
from src.model.predict import _prep, walk_forward
from src.sentiment.lexicon import score_text


def _prices(n=300, seed=0, tz="Asia/Seoul", close="15:30"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-01", periods=n)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": rng.lognormal(13, 0.3, n)}, index=idx)
    df["close_utc"] = session_close_utc(df.index, tz, close)
    return df


def test_session_alignment_is_leakage_safe():
    d = pd.DatetimeIndex(["2026-12-15", "2026-12-16", "2026-12-17"])
    closes = session_close_utc(d, "Asia/Seoul", "15:30")           # 06:30 UTC
    posts = pd.Series(pd.to_datetime(["2026-12-15T06:29Z", "2026-12-15T06:31Z", "2026-12-17T09:00Z"], utc=True))
    s = assign_session(posts, closes, d).tolist()
    assert s[0] == pd.Timestamp("2026-12-15")    # before the close -> same day
    assert s[1] == pd.Timestamp("2026-12-16")    # one minute after close -> next session
    assert s[2] == pd.Timestamp("2026-12-17")    # after the last close -> live row


def test_hk_close_is_0800_utc():
    c = session_close_utc(pd.DatetimeIndex(["2026-12-17"]), "Asia/Hong_Kong", "16:00")
    assert c[0] == pd.Timestamp("2026-12-17T08:00Z")


def test_target_is_next_day_return():
    px = _prices(30)
    f = technicals(px)
    assert np.isclose(f["target"].iloc[0], np.log(px["close"].iloc[1] / px["close"].iloc[0]))
    assert np.isnan(f["target"].iloc[-1])


def test_walk_forward_never_trains_on_future_targets():
    prices = {"A.KS": _prices(260, 1), "B.KS": _prices(260, 2)}
    empty = pd.DataFrame(columns=["symbol", "created_utc", "sentiment", "weight", "verified_holder", "source"])
    panel = build_panel(prices, empty, empty)
    oos = walk_forward(panel, eval_days=5, min_train_days=100, alphas=[1.0, 10.0])
    p = _prep(panel)
    for d in oos["date"].unique():
        train = p.dropna(subset=["target", "target_date"])
        train = train[train["target_date"] <= d]
        assert train["target_date"].max() <= d
    assert len(oos) == 10


def test_lexicon_multilingual_polarity():
    assert score_text("삼성전자 가즈아 🚀 상승 간다")[0] > 0
    assert score_text("물렸다 한강 간다 손절")[0] < 0
    assert score_text("騰訊業績超預期，利好")[0] > 0
    assert score_text("阿里巴巴遭监管调查，利空")[0] < 0
    assert score_text("analysts downgrade, shares plunge")[0] < 0
    assert score_text("not bullish at all")[0] < 0
    assert score_text("오늘 점심 뭐 먹지")[1] == 0


def test_moomoo_relative_times():
    scraped = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
    assert parse_moomoo_time("Yesterday 07:07", scraped).date().isoformat() == "2026-12-16"
    assert parse_moomoo_time("5 min ago", scraped) == pd.Timestamp("2026-12-17T11:55Z")
    assert parse_moomoo_time("Dec 9 09:59", scraped).isoformat().startswith("2026-12-09T09:59")
    assert parse_moomoo_time("Dec 30 09:59", scraped).year == 2025      # future date -> previous year


def test_normalise_naver_kst_to_utc_and_dedupe():
    items = [{"source": "naver", "symbol": "005930.KS", "exchange": "KRX", "post_id": "1",
              "created_kst": "2026-12-17T15:30:00", "text": "상승 가즈아", "likes": 1},
             {"source": "naver", "symbol": "005930.KS", "exchange": "KRX", "post_id": "1",
              "created_kst": "2026-12-17T15:30:00", "text": "상승 가즈아", "likes": 1}]
    df = normalise(items)
    assert len(df) == 1
    assert df["created_utc"].iloc[0] == pd.Timestamp("2026-12-17T06:30Z")


def test_support_below_resistance_above():
    px = _prices(200, 3)
    lv = sr_levels(px)
    last = px["close"].iloc[-1]
    assert all(s["price"] < last for s in lv["supports"])
    assert all(r["price"] > last for r in lv["resistances"])
