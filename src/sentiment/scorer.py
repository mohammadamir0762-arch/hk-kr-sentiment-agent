"""Hybrid scoring: lexicon on every post, Claude on a stratified sample.

Why hybrid: Samsung alone gets ~1,500 Naver posts a day. Scoring all of them
with an LLM is wasteful; scoring a smart sample (highest engagement + random
per ticker-day) captures most of the signal at a fraction of the cost, while
the lexicon keeps 100% coverage for counts and buzz metrics.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.config import Settings, get_logger
from src.sentiment.lexicon import score_text
from src.sentiment.llm import ClaudeScorer

log = get_logger("sentiment")

_TAG = re.compile(r"<[^>]+>")


def clean(text: str) -> str:
    text = _TAG.sub(" ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def engagement(df: pd.DataFrame) -> pd.Series:
    return (df["likes"].fillna(0) + df["dislikes"].fillna(0) + 2 * df["reposts"].fillna(0)
            + 2 * df["replies"].fillna(0) + df["views"].fillna(0) / 100.0)


def post_weight(df: pd.DataFrame) -> pd.Series:
    """Influence weight: engagement + audience size + skin-in-the-game (verified holder)."""
    followers = pd.to_numeric(df["author_followers"], errors="coerce").fillna(0)
    w = 1 + np.log1p(engagement(df)) + 0.25 * np.log1p(followers)
    w = w * np.where(df["verified_holder"].astype(bool), 1.5, 1.0)
    return w


def _sample_for_llm(df: pd.DataFrame, per_bucket: int) -> pd.Index:
    """Top-engagement half + random half from every (symbol, day) bucket."""
    picked = []
    df = df.assign(_day=df["created_utc"].dt.floor("D"), _eng=engagement(df))
    for _, g in df.groupby(["symbol", "_day"]):
        if len(g) <= per_bucket:
            picked.extend(g.index)
            continue
        top = g.nlargest(per_bucket // 2, "_eng").index
        rest = g.drop(top).sample(per_bucket - len(top), random_state=7).index
        picked.extend(top)
        picked.extend(rest)
    return pd.Index(picked)


def score_frame(df: pd.DataFrame, settings: Settings, kind: str, per_bucket: int = 30) -> pd.DataFrame:
    """Add sentiment columns to a posts/news frame."""
    if df.empty:
        return df.assign(lex_score=[], lex_hits=[], llm_score=[], relevance=[], sarcasm=[], gist_en=[],
                         sentiment=[], engine=[])
    df = df.reset_index(drop=True).copy()
    df["text"] = df["text"].map(clean)
    lex = df["text"].map(score_text)
    df["lex_score"] = [s for s, _ in lex]
    df["lex_hits"] = [h for _, h in lex]
    df["llm_score"] = np.nan
    df["relevance"] = np.nan
    df["sarcasm"] = False
    df["gist_en"] = ""

    cfg = settings["sentiment"]
    use_llm = cfg["engine"] == "claude" or (cfg["engine"] == "auto" and ClaudeScorer.available())
    if use_llm:
        idx = df.index if kind == "news" else _sample_for_llm(df, per_bucket)
        names = {t.symbol: t.name for t in settings.all_tickers}
        scorer = ClaudeScorer(cfg["model"], cfg["batch_size"])
        res = scorer.score_posts([{"uid": str(i), "symbol": df.at[i, "symbol"], "name": names.get(df.at[i, "symbol"], ""),
                                   "text": df.at[i, "text"]} for i in idx])
        for uid, r in res.items():
            i = int(uid)
            df.at[i, "llm_score"] = r["sentiment"]
            df.at[i, "relevance"] = r["relevance"]
            df.at[i, "sarcasm"] = r["sarcasm"]
            df.at[i, "gist_en"] = r["gist_en"]
        log.info("%s: Claude scored %d / %d (%d API calls)", kind, len(res), len(df), scorer.calls)

    # Final per-item sentiment: LLM where we have it; lexicon elsewhere (calibrated toward the LLM scale)
    if df["llm_score"].notna().sum() >= 30:
        both = df.dropna(subset=["llm_score"])
        both = both[both["lex_hits"] > 0]
        slope = float(np.clip(np.polyfit(both["lex_score"], both["llm_score"], 1)[0], 0.2, 1.5)) if len(both) > 10 else 1.0
    else:
        slope = 1.0
    df["sentiment"] = df["llm_score"].fillna(df["lex_score"] * slope).clip(-1, 1)
    df["engine"] = np.where(df["llm_score"].notna(), "claude", "lexicon")
    rel = df["relevance"].fillna(1.0)
    df["weight"] = (post_weight(df) if kind == "social" else 1.0) * (0.25 + 0.75 * rel)
    return df
