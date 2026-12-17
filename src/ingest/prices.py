"""Daily OHLCV bars (Yahoo Finance) + exchange session-close timestamps in UTC."""
from __future__ import annotations

from datetime import time

import pandas as pd

from src.config import CACHE, Settings, get_logger

log = get_logger("ingest.prices")


def fetch_prices(settings: Settings, use_cache: bool = False) -> dict[str, pd.DataFrame]:
    """Return {symbol: DataFrame[open, high, low, close, volume, close_utc]} indexed by session date."""
    import yfinance as yf

    symbols = [t.symbol for t in settings.all_tickers]
    cache = CACHE / "prices.pkl"
    if use_cache and cache.exists():
        raw = pd.read_pickle(cache)
    else:
        log.info("Downloading %s daily bars for %d tickers", settings["price_history"], len(symbols))
        raw = yf.download(symbols, period=settings["price_history"], interval="1d",
                          auto_adjust=True, group_by="ticker", progress=False, threads=True)
        raw.to_pickle(cache)

    out: dict[str, pd.DataFrame] = {}
    for t in settings.all_tickers:
        ex = settings.exchanges[t.exchange]
        try:
            df = raw[t.symbol].copy()
        except KeyError:
            log.error("No price data for %s", t.symbol)
            continue
        df.columns = [c.lower() for c in df.columns]
        df = df.dropna(subset=["close"])
        df = df[df["volume"].fillna(0) > 0] if "volume" in df else df
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        df["close_utc"] = session_close_utc(df.index, ex.timezone, ex.close_local)
        # drop a still-trading (partial) bar so "close" always means a settled close
        df = df[df["close_utc"] <= pd.Timestamp.now(tz="UTC")]
        out[t.symbol] = df[["open", "high", "low", "close", "volume", "close_utc"]]
        log.debug("%s: %d bars, last %s close %.2f", t.symbol, len(df), df.index[-1].date(), df["close"].iloc[-1])
    return out


def session_close_utc(dates: pd.DatetimeIndex, tz: str, close_local: str) -> pd.DatetimeIndex:
    hh, mm = map(int, close_local.split(":"))
    local = pd.DatetimeIndex([pd.Timestamp.combine(d.date(), time(hh, mm)) for d in dates])
    return local.tz_localize(tz).tz_convert("UTC")
