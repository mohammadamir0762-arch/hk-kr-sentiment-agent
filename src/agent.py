"""The agent: orchestrates ingest -> sentiment -> features -> model -> signals -> report."""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timedelta, timezone

import pandas as pd

from src.analytics.signals import build_cards, template_thesis
from src.config import OUTPUT, Settings, get_logger
from src.features.aggregate import build_panel
from src.ingest.apify_sources import collect_social, normalise
from src.ingest.news_exa import fetch_news, normalise_news
from src.ingest.prices import fetch_prices
from src.model import tracker
from src.model.predict import forecast_next, pick_champion, score_oos, walk_forward
from src.report.html_report import build_report
from src.sentiment.llm import ClaudeScorer, write_theses
from src.sentiment.scorer import score_frame

log = get_logger("agent")


class SentimentAgent:
    def __init__(self, settings: Settings, demo: bool = False, use_cache: bool = False):
        self.s = settings
        self.demo = demo
        self.use_cache = use_cache
        self.run_id = uuid.uuid4().hex[:8]
        self.timings: dict[str, float] = {}

    def _stage(self, name: str):
        agent = self

        class _T:
            def __enter__(self):
                self.t = time.time()
                log.info("▶ %s", name)

            def __exit__(self, *a):
                agent.timings[name] = round(time.time() - self.t, 1)
                log.info("✔ %s (%.1fs)", name, agent.timings[name])

        return _T()

    def run(self) -> dict:
        s = self.s
        now = datetime.now(timezone.utc)
        social_cutoff = now - timedelta(days=s["lookback_days"])
        news_start = now - timedelta(days=s["news_history_days"])

        with self._stage("1. prices (Yahoo Finance)"):
            prices = fetch_prices(s, use_cache=self.use_cache)

        with self._stage("2. social + news ingestion"):
            if self.demo:
                from src.demo import make_demo
                raw_posts, raw_news = make_demo(s, prices)
                social = normalise(raw_posts)
                news = normalise_news(raw_news)
            else:
                social = collect_social(s, social_cutoff, use_cache=self.use_cache)
                try:
                    news = fetch_news(s, news_start, use_cache=self.use_cache)
                except Exception as exc:
                    log.error("News ingestion failed: %s", exc)
                    news = normalise_news([])
            log.info("social posts: %d | news articles: %d", len(social), len(news))
            if social.empty and news.empty:
                raise RuntimeError("No social or news data collected - check APIFY_TOKEN / EXA_API_KEY or use --demo")

        with self._stage("3. sentiment scoring"):
            social = score_frame(social, s, "social")
            news = score_frame(news, s, "news")
            engine = "Claude + lexicon" if (social.get("engine", pd.Series(dtype=str)) == "claude").any() else "multilingual lexicon"
            social.to_csv(OUTPUT / "social_posts_scored.csv", index=False)
            news.to_csv(OUTPUT / "news_scored.csv", index=False)

        with self._stage("4. features (UTC session alignment)"):
            panel = build_panel(prices, social, news)
            panel.to_csv(OUTPUT / "feature_panel.csv", index=False)

        with self._stage("5. walk-forward validation + n+1 forecast"):
            m = s["model"]
            oos = walk_forward(panel, m["eval_days"], m["min_train_days"], m["ridge_alphas"])
            scores = pd.concat([score_oos(oos, "all"), score_oos(oos, "social")], ignore_index=True)
            champion = pick_champion(scores)
            forecast = forecast_next(panel, oos, m["ridge_alphas"], champion)
            oos.to_csv(OUTPUT / "oos_predictions.csv", index=False)
            scores.to_csv(OUTPUT / "model_scores.csv", index=False)
            log.info("Champion model: %s\n%s", champion, scores.to_string(index=False))
            tracker.record(forecast, self.demo)

        with self._stage("6. signals, levels, positions"):
            cards = build_cards(s, prices, social, news, panel, forecast, {})
            theses = self._theses(cards)
            for c in cards:
                th = next((x for x in theses.get(c["exchange"], {}).get("tickers", []) if x.get("symbol") == c["symbol"]), None)
                if th:
                    c["thesis"], c["key_risk"] = th["thesis"], th["key_risk"]
                else:
                    c["thesis"], c["key_risk"] = template_thesis(c)

        with self._stage("7. report"):
            meta = {"demo": self.demo, "n_posts": len(social), "n_news": len(news), "engine": engine,
                    "generated": now.strftime("%Y-%m-%d %H:%M UTC"), "run_id": self.run_id,
                    "summaries": self._template_summaries(cards)}
            report = OUTPUT / "report.html"
            build_report(s, cards, prices, oos, scores, champion, meta, theses, report)
            (OUTPUT / "signals.json").write_text(json.dumps({"meta": meta, "tickers": cards}, ensure_ascii=False,
                                                            indent=2, default=str), encoding="utf-8")
            flat = pd.DataFrame([{k: v for k, v in c.items() if not isinstance(v, (list, dict))} |
                                 {"position": c["position"]["side"], "stop": c["position"]["stop"],
                                  "target": c["position"]["target"], "support_1": c["supports"][0]["price"],
                                  "resistance_1": c["resistances"][0]["price"]} for c in cards])
            flat.to_csv(OUTPUT / "signals.csv", index=False)
            log.info("Report -> %s", report)
        return {"report": str(report), "cards": cards, "scores": scores, "champion": champion, "timings": self.timings}

    def _theses(self, cards: list[dict]) -> dict:
        if not ClaudeScorer.available():
            return {}
        scorer = ClaudeScorer(self.s["sentiment"]["model"])
        out = {}
        for code in self.s.exchanges:
            payload = [{k: c[k] for k in ("symbol", "name", "price", "change_pct", "mentions", "sentiment_score",
                                          "sentiment_label", "news_sentiment", "direction", "pred_close", "pred_ret_pct",
                                          "position", "flags")} |
                       {"support": c["supports"][0]["price"], "resistance": c["resistances"][0]["price"],
                        "top_posts_en": [p.get("gist_en") or p["text"][:120] for p in c["top_posts"]],
                        "top_news": [n["title"] for n in c["top_news"]]}
                       for c in cards if c["exchange"] == code]
            out[code] = write_theses(scorer, code, payload)
        return out

    def _template_summaries(self, cards: list[dict]) -> dict:
        out = {}
        for code in self.s.exchanges:
            cs = [c for c in cards if c["exchange"] == code]
            if not cs:
                continue
            avg = sum(c["sentiment_score"] for c in cs) / len(cs)
            loud = max(cs, key=lambda c: c["mentions"])
            bull = [c["symbol"] for c in cs if c["direction"] == "BULLISH"]
            bear = [c["symbol"] for c in cs if c["direction"] == "BEARISH"]
            out[code] = (f"Average crowd sentiment {avg:+.0f}/100. Most discussed: {loud['symbol']} ({loud['mentions']:,} posts). "
                         f"Bullish calls: {', '.join(bull) or 'none'}. Bearish calls: {', '.join(bear) or 'none'}.")
        return out
