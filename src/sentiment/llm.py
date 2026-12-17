"""Claude-powered sentiment for multilingual retail posts + an analyst 'thesis' writer.

* Batches ~40 posts per call, structured JSON output (schema-validated by the API).
* Returns sentiment [-1, 1], relevance [0, 1] (is the post really about this
  stock?), sarcasm flag and an English gist so non-Korean/Chinese readers can
  audit the crowd.
* Results are cached by content hash -> re-runs are free and deterministic.
"""
from __future__ import annotations

import hashlib
import json

from src.config import CACHE, env, get_logger

log = get_logger("sentiment.llm")

_CACHE_FILE = CACHE / "llm_sentiment.json"

POST_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "sentiment": {"type": "number"},
                    "relevance": {"type": "number"},
                    "sarcasm": {"type": "boolean"},
                    "gist_en": {"type": "string"},
                },
                "required": ["id", "sentiment", "relevance", "sarcasm", "gist_en"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

SYSTEM = """You score retail-investor and news text about Hong Kong and Korean stocks for a trading model.
Posts come from Naver 종목토론실, Telegram channels, Moomoo/Futu community and news. They are in Korean,
Simplified/Traditional Chinese, Cantonese slang or English, and are full of slang, sarcasm and memes
(e.g. 떡상/떡락, 가즈아, 한강, 설거지, 坐艇, 割韭菜, 抄底, "to the moon").

For each item return:
- sentiment: expected price impact for the named stock over the next trading day, from -1 (very bearish)
  to +1 (very bullish); 0 for neutral, off-topic or pure questions. Read sarcasm for its real meaning.
- relevance: 0 to 1, how much the text is really about the named stock (spam, ads, unrelated chatter -> near 0).
- sarcasm: true if the literal wording is the opposite of the meaning.
- gist_en: at most 15 English words summarising the post.
Return every id you were given, exactly once."""


def _key(symbol: str, text: str) -> str:
    return hashlib.sha1(f"{symbol}|{text}".encode("utf-8")).hexdigest()


class ClaudeScorer:
    def __init__(self, model: str, batch_size: int = 40):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model
        self.batch_size = batch_size
        self.cache: dict = json.loads(_CACHE_FILE.read_text()) if _CACHE_FILE.exists() else {}
        self.calls = 0

    @staticmethod
    def available() -> bool:
        return bool(env("ANTHROPIC_API_KEY") or env("ANTHROPIC_AUTH_TOKEN"))

    def _call(self, system: str, user: str, schema: dict, max_tokens: int = 16000) -> dict | None:
        import anthropic

        try:
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.RateLimitError as exc:
            log.warning("Claude rate limited: %s", exc)
            return None
        except anthropic.APIStatusError as exc:
            log.error("Claude API error %s: %s", exc.status_code, exc.message)
            return None
        except anthropic.APIConnectionError as exc:
            log.error("Claude connection error: %s", exc)
            return None
        self.calls += 1
        if resp.stop_reason in ("refusal", "max_tokens"):
            log.warning("Claude stop_reason=%s - falling back to lexicon for this batch", resp.stop_reason)
            return None
        text = next((b.text for b in resp.content if b.type == "text"), None)
        return json.loads(text) if text else None

    def score_posts(self, posts: list[dict]) -> dict[str, dict]:
        """posts: [{uid, symbol, name, text}] -> {uid: {sentiment, relevance, sarcasm, gist_en}}"""
        out: dict[str, dict] = {}
        todo = []
        for p in posts:
            k = _key(p["symbol"], p["text"])
            if k in self.cache:
                out[p["uid"]] = self.cache[k]
            else:
                todo.append(p)
        log.info("Claude scoring: %d cached, %d new posts (%d batches)",
                 len(out), len(todo), -(-len(todo) // self.batch_size))
        for i in range(0, len(todo), self.batch_size):
            batch = todo[i:i + self.batch_size]
            lines = [{"id": str(j), "stock": f"{p['name']} ({p['symbol']})", "text": p["text"][:700]}
                     for j, p in enumerate(batch)]
            data = self._call(SYSTEM, json.dumps(lines, ensure_ascii=False), POST_SCHEMA)
            if not data:
                continue
            for item in data.get("items", []):
                try:
                    p = batch[int(item["id"])]
                except (ValueError, IndexError):
                    continue
                rec = {
                    "sentiment": max(-1.0, min(1.0, float(item["sentiment"]))),
                    "relevance": max(0.0, min(1.0, float(item["relevance"]))),
                    "sarcasm": bool(item["sarcasm"]),
                    "gist_en": item["gist_en"][:160],
                }
                out[p["uid"]] = rec
                self.cache[_key(p["symbol"], p["text"])] = rec
            _CACHE_FILE.write_text(json.dumps(self.cache, ensure_ascii=False))
        return out


THESIS_SCHEMA = {
    "type": "object",
    "properties": {
        "tickers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "thesis": {"type": "string"},
                    "key_risk": {"type": "string"},
                },
                "required": ["symbol", "thesis", "key_risk"],
                "additionalProperties": False,
            },
        },
        "market_summary": {"type": "string"},
    },
    "required": ["tickers", "market_summary"],
    "additionalProperties": False,
}

THESIS_SYSTEM = """You are a sell-side style analyst writing for a trading desk. You get computed metrics
(price, model forecast, crowd and news sentiment, support/resistance, top posts) for one exchange.
For each ticker write a 1-2 sentence thesis that ties the numbers together (do not invent numbers that are
not given) and one key risk. Then a 2-sentence market summary for the exchange. Be concrete and sober."""


def write_theses(scorer: ClaudeScorer, exchange: str, payload: list[dict]) -> dict:
    data = scorer._call(THESIS_SYSTEM, json.dumps({"exchange": exchange, "tickers": payload},
                                                  ensure_ascii=False, default=str), THESIS_SCHEMA, 8000)
    return data or {}
