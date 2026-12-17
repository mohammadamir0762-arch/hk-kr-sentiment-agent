# HK + KR Social-Sentiment Price-Prediction Agent

An end-to-end Python agent that scrapes retail-investor chatter and news for **10 stocks on two exchanges**
(Hang Seng/HKEX and KOSPI/KRX), turns it into leakage-safe sentiment features, predicts each stock's
**next-session (n+1) close**, checks those predictions out-of-sample, and produces a **visual trading report**.

```
python run.py --demo     # no keys needed: real prices + synthetic posts -> full report in ~20 s
python run.py            # live: Apify + Exa (+ optional Claude)
python run.py check      # next day: score yesterday's n+1 forecasts against the real closes
```

![pipeline](https://img.shields.io/badge/pipeline-Apify%20→%20Exa%20→%20Claude%20→%20Walk--forward%20→%20Report-60a5fa)

---

## What the task asked for → where it is

| Requirement | Implementation |
|---|---|
| 2 social sources per exchange, via **Apify** | **HKEX:** Futu/**Moomoo community** + **Telegram** · **KRX:** **Naver 종목토론실** + **Telegram** ([src/ingest/apify_sources.py](src/ingest/apify_sources.py)) |
| 5 assets per exchange, ticker / cashtag / keyword search, last 10 days | Ticker pages (Moomoo `$TENCENT (00700.HK)$` cashtags, Naver item code) + keyword search in Telegram (騰訊/腾讯/Tencent, 삼성전자…) — [config.yaml](config.yaml) |
| Timestamps in UTC, text, engagement, follower counts | One schema for all sources: `created_utc, text, likes, dislikes, replies, views, author_followers` (Telegram channel subscribers), plus Naver's **verified-shareholder** flag |
| Align with price bars | Each post is mapped to the first session whose **close (in UTC)** is after it — see *Leakage-safe alignment* |
| News via **exa.com** | [src/ingest/news_exa.py](src/ingest/news_exa.py), 60 days of history so the model has more than 10 days to learn from |
| Per ticker: ticker, name, price, sentiment, direction, position, support/resistance | `output/signals.json` / `signals.csv` and the report cards |
| Visual report, sorted by mentions / sentiment / direction per exchange | `output/report.html` |
| Predict n+1 and check results | Walk-forward backtest vs random walk + a prediction log scored by `python run.py check` |

## Architecture

```
Apify actors ─┐                               ┌─ walk-forward ridge models ─┐
 Telegram     │   normalise   hybrid          │  (random walk / price /     │   signals:
 Naver        ├─► to UTC  ──► sentiment ──►   │   price+sentiment /         ├─► direction, position,
 Moomoo       │   + dedupe    lexicon 100%    │   ensemble) chosen by OOS   │   S/R, flags, thesis
Exa news ─────┘               Claude sample   └─ n+1 forecast + 68% band ───┘        │
Yahoo prices ──────────────► session-aligned daily features ──────────────────────► HTML report
```

| Stage | File |
|---|---|
| Orchestrator (7 timed stages) | [src/agent.py](src/agent.py) |
| Apify scraping (3 actors, page functions) | [src/ingest/apify_sources.py](src/ingest/apify_sources.py) |
| Exa news | [src/ingest/news_exa.py](src/ingest/news_exa.py) |
| Prices + session closes | [src/ingest/prices.py](src/ingest/prices.py) |
| Lexicon (KO / ZH / Cantonese / EN slang) | [src/sentiment/lexicon.py](src/sentiment/lexicon.py) |
| Claude scoring + analyst theses | [src/sentiment/llm.py](src/sentiment/llm.py) |
| Features + alignment | [src/features/aggregate.py](src/features/aggregate.py) |
| Model + validation | [src/model/predict.py](src/model/predict.py) |
| Forecast log + `check` | [src/model/tracker.py](src/model/tracker.py) |
| Support / resistance | [src/analytics/levels.py](src/analytics/levels.py) |
| Signals, positions, flags | [src/analytics/signals.py](src/analytics/signals.py) |
| Report | [src/report/html_report.py](src/report/html_report.py) |

## Data sources and Apify actors

All scraping runs on **public, Apify-maintained actors** with our own page functions, so anyone with an Apify
token can reproduce it. No private actor to share.

| Source | Exchange | Apify actor | What we read |
|---|---|---|---|
| Telegram public channels | HKEX + KRX | `apify/cheerio-scraper` | `t.me/s/<channel>?q=<keyword>`, paging back with `before=`; text, UTC time, views, reactions, channel **subscribers** |
| Naver Finance 종목토론실 | KRX | `apify/cheerio-scraper` (JSON mode) | Naver's discussion feed, 100 posts/page; likes, dislikes, views, **verified holder** flag |
| Futu/Moomoo community | HKEX | `apify/puppeteer-scraper` | Stock community page, infinite scroll; text, cashtags, likes, comments |
| Exa | both | Exa API (`category="news"`) | Recent news per ticker, title + highlights |
| Yahoo Finance | both | `yfinance` | 2 years of daily OHLCV |

Telegram channels (editable in `config.yaml`): HK `jin10data, zaobaosg, cls_telegraph, hket_news, jin10`;
KR `corevalue, Yeouido_Lab, sejongdata2013, hanaresearch, bornlupin, darthacking, FastStockNews`.

## Methods

**Leakage-safe alignment.** A post belongs to session *t* if `close(t-1) < created_utc ≤ close(t)`
(HKEX closes 08:00 UTC, KRX 06:30 UTC). So every feature in row *t* was public before the close of *t*, and the
target is the return from close *t* to close *t+1*. Posts after the latest close go into the live row, the
freshest input for the n+1 call.

**Hybrid sentiment.** Samsung alone gets about 1,500 Naver posts a day. The multilingual lexicon scores
**every** post (free, so mention counts and buzz never depend on budget). If `ANTHROPIC_API_KEY` is set, Claude
scores a **stratified sample** (top-engagement half + random half of each ticker-day, all news). It returns
sentiment, relevance (spam ≈ 0), a sarcasm flag and an **English gist**, so a reviewer who does not read Korean
or Chinese can still check the crowd. The lexicon is then rescaled to the LLM's scale. Results are cached by
content hash, so re-runs cost nothing.

**Influence weighting.** `w = 1 + ln(1+engagement) + 0.25·ln(1+followers)`, ×1.5 for verified shareholders, ×
relevance.

**Features (per ticker-day).** Technicals (1/5/20-day returns, volatility, RSI, distance from MA20, volume z,
range); crowd (weighted sentiment, bull share, disagreement, mention z-score); news (sentiment, count);
availability masks.

**Model + validation.** Pooled ridge regression on next-day log return, scaler and α re-fitted **inside every
training window** (time-series CV). Expanding-window **walk-forward** over the last 60 sessions. A training row is
used only if its target date ≤ the forecast date, so holidays between the two markets cannot leak. Four
contenders are scored on the same OOS days: random walk, price-only, price+sentiment, ensemble. Metrics: price
MAPE, RMSE, **skill vs random walk**, hit rate, rank IC, and directional P&L, both for all days and for the
**social-data window** only. The champion (lowest OOS RMSE) makes the live forecast. Its 68% band comes from each
ticker's own OOS residuals.

**Signals.** Direction = ½·tanh(3·forecast/σ) + ½·(crowd/news blend). Position: stop beyond the nearest
support/resistance ± 0.5 ATR, target at the next opposite level, **trade only if R:R ≥ 1.2**, size = 1% equity
risk ÷ stop distance (cap 25%). Support/resistance: fractal swing points clustered within 0.6 ATR, ranked by
touches × recency, with floor pivots as backup.

**Extra flags.** Buzz spike (mentions > 2σ) · Crowd-vs-news divergence · Contrarian warning (euphoric crowd and
RSI > 70) · Capitulation watch · **Holder-vs-tourist gap** (Naver verified shareholders vs everyone else) ·
Testing support/resistance · optional Claude analyst thesis and key risk per ticker.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add APIFY_TOKEN, EXA_API_KEY (ANTHROPIC_API_KEY optional)

python run.py --demo --open   # see everything without keys
python run.py --open          # live run (Apify runs take a few minutes)
python run.py --cached        # re-analyse cached scrape data, 0 credits
python run.py check           # after the next close: score the logged n+1 forecasts
pytest -q                     # tests: alignment, leakage, time parsing, lexicon, levels
```

Outputs in `output/`: `report.html`, `signals.json`, `signals.csv`, `model_scores.csv`,
`oos_predictions.csv`, `predictions_log.csv`, `check_report.csv`, `social_posts_scored.csv`,
`news_scored.csv`, `feature_panel.csv`.

Everything (tickers, channels, actors, windows, risk) is set in [config.yaml](config.yaml).

## Limitations

* 10 days of social data is a short sample, so sentiment coefficients are noisy. The report shows the
  social-window metrics separately and says when no model beats the random walk.
* Moomoo shows relative times ("Yesterday 07:07") in the browser's time zone. We record that zone and convert
  to UTC.
* LIHKG has an anti-bot challenge, so we used Moomoo and Telegram for Hong Kong rather than work around it.
* Research only, not investment advice. "Short" means short or hedge where the market allows it.
