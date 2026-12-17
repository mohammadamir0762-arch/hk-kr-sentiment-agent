"""Align posts to price bars (leakage-safe) and build the daily feature panel.

Alignment rule (all in UTC):
    a post belongs to session t  <=>  close_{t-1} < created_utc <= close_t
so every feature in row t was public *before* the close of day t, and the
target is the return from close_t to close_{t+1}. Posts after the latest
close go into the latest row (they are the freshest input for the n+1 call).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TECH_FEATURES = ["ret_1", "ret_5", "ret_20", "vol_10", "rsi_14", "dist_ma20", "vol_z", "hl_range"]
SENT_FEATURES = ["soc_sent", "soc_mentions_z", "soc_bull_ratio", "soc_disagree", "news_sent", "news_count",
                 "has_social", "has_news"]


def assign_session(created_utc: pd.Series, close_utc: pd.DatetimeIndex, dates: pd.DatetimeIndex) -> pd.Series:
    """Map each timestamp to the first session whose close is >= the timestamp."""
    # compare in one unit (pandas may store us/s resolution -> force ns on both sides)
    closes = pd.DatetimeIndex(close_utc).tz_convert("UTC").as_unit("ns").asi8
    stamps = pd.DatetimeIndex(pd.to_datetime(created_utc, utc=True)).as_unit("ns").asi8
    pos = np.searchsorted(closes, stamps, side="left")
    pos = np.clip(pos, 0, len(dates) - 1)      # after the last close -> latest session (live row)
    return pd.Series(dates[pos], index=created_utc.index)


def technicals(px: pd.DataFrame) -> pd.DataFrame:
    c = px["close"]
    lr = np.log(c).diff()
    f = pd.DataFrame(index=px.index)
    f["ret_1"] = lr
    f["ret_5"] = np.log(c / c.shift(5))
    f["ret_20"] = np.log(c / c.shift(20))
    f["vol_10"] = lr.rolling(10).std()
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi_14"] = (100 - 100 / (1 + up / dn.replace(0, np.nan))) / 100 - 0.5
    f["dist_ma20"] = c / c.rolling(20).mean() - 1
    v = np.log1p(px["volume"])
    f["vol_z"] = (v - v.rolling(20).mean()) / v.rolling(20).std()
    f["hl_range"] = (px["high"] - px["low"]) / c
    f["target"] = lr.shift(-1)                 # next-day log return (NaN on the live row)
    return f


def daily_sentiment(scored: pd.DataFrame, px: pd.DataFrame, prefix: str) -> pd.DataFrame:
    if scored.empty:
        return pd.DataFrame(index=px.index)
    s = scored.copy()
    s["session"] = assign_session(s["created_utc"], pd.DatetimeIndex(px["close_utc"]), px.index)
    s["ws"] = s["weight"] * s["sentiment"]
    g = s.groupby("session")
    out = pd.DataFrame(index=px.index)
    out[f"{prefix}_count"] = g.size()
    out[f"{prefix}_sent"] = g["ws"].sum() / g["weight"].sum()
    out[f"{prefix}_bull_ratio"] = g["sentiment"].apply(lambda x: (x > 0.1).sum() / max(1, ((x > 0.1) | (x < -0.1)).sum()))
    out[f"{prefix}_disagree"] = g["sentiment"].std()
    out[f"{prefix}_engagement"] = g["weight"].sum()
    if "verified_holder" in s:
        h = s[s["verified_holder"].astype(bool)]
        if not h.empty:
            hg = h.groupby("session")
            out[f"{prefix}_holder_sent"] = hg["ws"].sum() / hg["weight"].sum()
    return out


def build_panel(prices: dict[str, pd.DataFrame], social: pd.DataFrame, news: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for sym, px in prices.items():
        f = technicals(px)
        soc = daily_sentiment(social[social["symbol"] == sym] if not social.empty else social, px, "soc")
        nws = daily_sentiment(news[news["symbol"] == sym] if not news.empty else news, px, "news")
        f = f.join(soc).join(nws)
        for col in ["soc_count", "soc_sent", "soc_bull_ratio", "soc_disagree", "soc_engagement",
                    "news_count", "news_sent", "soc_holder_sent"]:
            if col not in f:
                f[col] = np.nan
        f["has_social"] = f["soc_count"].notna().astype(float)
        f["has_news"] = f["news_count"].notna().astype(float)
        # buzz: today's mentions vs the trailing mean of the observed window
        cnt = f["soc_count"]
        f["soc_mentions_z"] = ((cnt - cnt.expanding(3).mean().shift(1)) / cnt.expanding(3).std().shift(1)).clip(-4, 4)
        f["soc_bull_ratio"] = f["soc_bull_ratio"] - 0.5
        f["close"] = px["close"]
        f["symbol"] = sym
        frames.append(f)
    panel = pd.concat(frames).reset_index(names="date")
    fill0 = ["soc_sent", "soc_mentions_z", "soc_bull_ratio", "soc_disagree", "news_sent", "news_count", "soc_count"]
    panel[fill0] = panel[fill0].fillna(0.0)
    panel["news_count"] = np.log1p(panel["news_count"])
    return panel
