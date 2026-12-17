"""Turn model + sentiment + levels into one trade-ready card per ticker."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analytics.levels import sr_levels
from src.config import Settings


def _recency_weighted(df: pd.DataFrame, now: pd.Timestamp, half_life_days: float = 3.0) -> float:
    if df.empty:
        return 0.0
    age = (now - df["created_utc"]).dt.total_seconds() / 86400
    w = df["weight"] * np.power(0.5, age / half_life_days)
    return float((w * df["sentiment"]).sum() / w.sum()) if w.sum() > 0 else 0.0


def _label(x: float) -> str:
    return ("Very Bullish" if x >= 0.45 else "Bullish" if x >= 0.15 else
            "Very Bearish" if x <= -0.45 else "Bearish" if x <= -0.15 else "Neutral")


def build_cards(settings: Settings, prices: dict[str, pd.DataFrame], social: pd.DataFrame, news: pd.DataFrame,
                panel: pd.DataFrame, forecast: pd.DataFrame, theses: dict) -> list[dict]:
    now = pd.Timestamp.now(tz="UTC")
    risk = settings["risk"]
    nw = settings["sentiment"]["news_weight"]
    cards = []
    for t in settings.all_tickers:
        if t.symbol not in prices:
            continue
        px = prices[t.symbol]
        ex = settings.exchanges[t.exchange]
        soc = social[social["symbol"] == t.symbol] if not social.empty else social
        nws = news[news["symbol"] == t.symbol] if not news.empty else news
        nws10 = nws[nws["created_utc"] >= now - pd.Timedelta(days=settings["lookback_days"])] if not nws.empty else nws
        fc = forecast[forecast["symbol"] == t.symbol].iloc[0]
        lv = sr_levels(px)
        close = float(px["close"].iloc[-1])
        prev = float(px["close"].iloc[-2])
        a = lv["atr"]

        soc_s = _recency_weighted(soc, now)
        news_s = _recency_weighted(nws10, now)
        has_soc, has_news = len(soc) > 0, len(nws10) > 0
        w_news = nw if (has_soc and has_news) else (1.0 if has_news else 0.0)
        combined = (1 - w_news) * soc_s + w_news * news_s

        # sentiment momentum: last 3 days vs the 7 before
        if has_soc:
            recent = soc[soc["created_utc"] >= now - pd.Timedelta(days=3)]
            older = soc[soc["created_utc"] < now - pd.Timedelta(days=3)]
            mom = (np.average(recent["sentiment"], weights=recent["weight"]) if len(recent) else 0) - \
                  (np.average(older["sentiment"], weights=older["weight"]) if len(older) else 0)
        else:
            mom = 0.0

        z = fc["pred_ret"] / max(fc["sigma_ret"], 1e-6)
        # blend: model edge (in sigma units) and the crowd/news read, equally weighted
        score = 0.5 * np.tanh(3 * z) + 0.5 * combined
        direction = "BULLISH" if score > 0.1 else "BEARISH" if score < -0.1 else "NEUTRAL"

        sup = lv["supports"][0]["price"]
        res = lv["resistances"][0]["price"]
        if direction == "BULLISH":
            stop = sup - risk["atr_stop_mult"] * a
            target = res if res - close > 0.5 * a else (lv["resistances"][1]["price"] if len(lv["resistances"]) > 1 else close + 2 * a)
            rr = (target - close) / max(close - stop, 1e-9)
            side = "LONG" if rr >= 1.2 else "WAIT (poor R:R)"
        elif direction == "BEARISH":
            stop = res + risk["atr_stop_mult"] * a
            target = sup if close - sup > 0.5 * a else (lv["supports"][1]["price"] if len(lv["supports"]) > 1 else close - 2 * a)
            rr = (close - target) / max(stop - close, 1e-9)
            side = "SHORT / HEDGE" if rr >= 1.2 else "WAIT (poor R:R)"
        else:
            stop, target, rr, side = None, None, None, "FLAT"
        size_pct = None
        if side in ("LONG", "SHORT / HEDGE"):
            stop_dist = abs(close - stop) / close
            size_pct = round(min(25.0, risk["account_risk_pct"] / max(stop_dist, 1e-6)), 1)

        # creative flags
        flags = []
        row = panel[panel["symbol"] == t.symbol].sort_values("date").iloc[-1]
        if row["soc_mentions_z"] > 2:
            flags.append(("Buzz spike", f"mentions {row['soc_mentions_z']:.1f}σ above the 10-day norm"))
        if has_soc and has_news and abs(soc_s) > 0.12 and abs(news_s) > 0.12 and np.sign(soc_s) != np.sign(news_s):
            flags.append(("Crowd vs news divergence", "retail and news disagree - historically a volatility tell"))
        rsi_raw = (row["rsi_14"] + 0.5) * 100
        if soc_s > 0.35 and rsi_raw > 70:
            flags.append(("Contrarian warning", f"euphoric crowd with RSI {rsi_raw:.0f} (overbought)"))
        if soc_s < -0.35 and rsi_raw < 30:
            flags.append(("Capitulation watch", f"panicking crowd with RSI {rsi_raw:.0f} (oversold)"))
        if has_soc and soc["verified_holder"].any():
            h = soc[soc["verified_holder"]]
            nh = soc[~soc["verified_holder"]]
            if len(h) > 20 and len(nh) > 20:
                hs, ns = np.average(h["sentiment"], weights=h["weight"]), np.average(nh["sentiment"], weights=nh["weight"])
                if abs(hs - ns) > 0.1:
                    flags.append(("Holder vs tourist gap",
                                  f"verified shareholders {hs:+.2f} vs non-holders {ns:+.2f}"))
        if close - sup < 0.75 * a:
            flags.append(("Testing support", f"{(close - sup) / a:.1f} ATR above support"))
        if res - close < 0.75 * a:
            flags.append(("Testing resistance", f"{(res - close) / a:.1f} ATR below resistance"))

        top = pd.DataFrame()
        if has_soc:
            top = soc.assign(rank=soc["weight"] * soc["sentiment"].abs()).nlargest(4, "rank")
        th = next((x for x in theses.get(t.exchange, {}).get("tickers", []) if x.get("symbol") == t.symbol), {})

        daily = pd.DataFrame()
        if has_soc:
            d = soc.assign(day=soc["created_utc"].dt.tz_convert(ex.timezone).dt.date, ws=soc["weight"] * soc["sentiment"])
            g = d.groupby("day")
            daily = pd.DataFrame({"mentions": g.size(), "sentiment": g["ws"].sum() / g["weight"].sum()}).reset_index()

        cards.append({
            "symbol": t.symbol, "name": t.name, "exchange": t.exchange, "currency": ex.currency,
            "price": round(close, 3), "change_pct": round((close / prev - 1) * 100, 2),
            "last_date": str(px.index[-1].date()),
            "mentions": int(len(soc)), "mentions_by_source": soc["source"].value_counts().to_dict() if has_soc else {},
            "engagement": round(float(soc["weight"].sum()), 1) if has_soc else 0.0,
            "news_count": int(len(nws10)),
            "social_sentiment": round(soc_s, 3), "news_sentiment": round(news_s, 3),
            "sentiment_score": round(combined * 100, 1), "sentiment_label": _label(combined),
            "sentiment_momentum": round(float(mom), 3),
            "bull_share": round(float((soc["sentiment"] > 0.1).sum() / max(1, ((soc["sentiment"].abs()) > 0.1).sum())), 3) if has_soc else None,
            "direction": direction, "conviction": round(float(abs(score)), 2),
            "pred_close": round(float(fc["pred_close"]), 3), "pred_ret_pct": round(float(fc["pred_ret"]) * 100, 3),
            "band_low": round(float(fc["band_low"]), 3), "band_high": round(float(fc["band_high"]), 3),
            "model": fc["model"],
            "position": {"side": side, "entry": round(close, 3),
                         "stop": round(stop, 3) if stop else None, "target": round(target, 3) if target else None,
                         "rr": round(rr, 2) if rr else None, "size_pct_equity": size_pct},
            "supports": lv["supports"], "resistances": lv["resistances"], "pivots": lv["pivots"], "atr": a,
            "flags": flags,
            "top_posts": [{"source": r["source"], "sentiment": round(r["sentiment"], 2), "text": r["text"][:220],
                           "gist_en": r.get("gist_en", ""), "url": r["url"],
                           "time": r["created_utc"].strftime("%m-%d %H:%M UTC")} for _, r in top.iterrows()],
            "top_news": [{"title": r["title"][:160], "url": r["url"], "domain": r["domain"],
                          "sentiment": round(r["sentiment"], 2)}
                         for _, r in nws10.sort_values("created_utc", ascending=False).head(4).iterrows()] if has_news else [],
            "daily": daily.astype({"day": str}).to_dict("records") if len(daily) else [],
            "thesis": th.get("thesis", ""), "key_risk": th.get("key_risk", ""),
        })
    return cards


def template_thesis(c: dict) -> tuple[str, str]:
    """Deterministic fallback when no LLM key: still a readable one-liner."""
    lead = f"{c['sentiment_label']} crowd ({c['mentions']} posts, score {c['sentiment_score']:+.0f})"
    f = lambda x: f"{x:,.0f}" if abs(x) >= 1000 else f"{x:,.2f}"
    fc = f"model sees {c['pred_ret_pct']:+.2f}% to {f(c['pred_close'])}"
    lvl = f"support {f(c['supports'][0]['price'])} / resistance {f(c['resistances'][0]['price'])}"
    risk = c["flags"][0][1] if c["flags"] else "low-signal day; sentiment edge is small vs daily volatility"
    return f"{lead}; {fc}; trading between {lvl}.", risk
