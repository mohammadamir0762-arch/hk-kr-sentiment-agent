"""Recent, relevant news per ticker from Exa (exa.ai neural search)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from src.config import RAW, Settings, Ticker, env, get_logger

log = get_logger("ingest.exa")

NEWS_COLUMNS = ["source", "exchange", "symbol", "post_id", "created_utc", "title", "text", "url", "domain"]


def _query(t: Ticker) -> str:
    return f"{t.name} ({t.symbol}) stock news: earnings, guidance, analyst rating, price move"


def fetch_news(settings: Settings, start: datetime, use_cache: bool = False) -> pd.DataFrame:
    cache = RAW / "exa_news.json"
    if use_cache and cache.exists():
        items = json.loads(cache.read_text(encoding="utf-8"))
    else:
        key = env("EXA_API_KEY")
        if not key:
            raise RuntimeError("EXA_API_KEY is not set (see .env.example)")
        from exa_py import Exa

        exa = Exa(key)
        items = []
        cfg = settings["exa"]
        for t in settings.all_tickers:
            try:
                res = exa.search(
                    _query(t),
                    num_results=cfg["results_per_ticker"],
                    type=cfg.get("search_type", "auto"),
                    category="news",
                    start_published_date=start.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                    end_published_date=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                    contents={"text": {"max_characters": 1500}, "highlights": True},
                )
            except Exception as exc:
                log.error("Exa search failed for %s: %s", t.symbol, exc)
                continue
            for r in res.results:
                items.append({
                    "symbol": t.symbol, "exchange": t.exchange,
                    "id": getattr(r, "id", None) or r.url, "url": r.url,
                    "title": getattr(r, "title", "") or "",
                    "published": getattr(r, "published_date", None),
                    "text": (getattr(r, "text", "") or "")[:1500],
                    "highlights": getattr(r, "highlights", None) or [],
                })
            log.info("Exa %s: %d articles", t.symbol, len(res.results))
        cache.write_text(json.dumps(items, ensure_ascii=False, default=str), encoding="utf-8")
    return normalise_news(items)


def normalise_news(items: list[dict]) -> pd.DataFrame:
    rows = []
    for it in items:
        if not it.get("published"):
            continue
        body = " ".join(it.get("highlights") or []) or it.get("text", "")
        rows.append({
            "source": "exa_news", "exchange": it["exchange"], "symbol": it["symbol"],
            "post_id": f"exa:{it['id']}", "created_utc": pd.Timestamp(it["published"], tz="UTC")
            if pd.Timestamp(it["published"]).tzinfo is None else pd.Timestamp(it["published"]).tz_convert("UTC"),
            "title": it.get("title", ""), "text": f"{it.get('title', '')}. {body}".strip(),
            "url": it.get("url"), "domain": (it.get("url") or "").split("/")[2] if it.get("url") else "",
        })
    df = pd.DataFrame(rows, columns=NEWS_COLUMNS)
    if not df.empty:
        df["created_utc"] = pd.to_datetime(df["created_utc"], utc=True)
        df = df.drop_duplicates(subset=["symbol", "url"]).reset_index(drop=True)
    return df
