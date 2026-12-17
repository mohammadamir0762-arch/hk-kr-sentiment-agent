"""Live forecast log + `check` command: score yesterday's n+1 calls against real closes."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import OUTPUT, get_logger

log = get_logger("tracker")
LOG_FILE = OUTPUT / "predictions_log.csv"


def record(forecast: pd.DataFrame, demo: bool) -> None:
    rows = forecast[["symbol", "date", "close", "pred_close", "pred_ret", "band_low", "band_high", "model"]].copy()
    rows = rows.rename(columns={"date": "base_date", "close": "base_close"})
    rows.insert(0, "run_utc", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    rows["demo"] = demo
    if LOG_FILE.exists():
        old = pd.read_csv(LOG_FILE)
        rows = pd.concat([old, rows])
        rows["base_date"] = pd.to_datetime(rows["base_date"]).dt.strftime("%Y-%m-%d")
        rows = rows.drop_duplicates(subset=["symbol", "base_date", "model"], keep="last")
    rows.to_csv(LOG_FILE, index=False)
    log.info("Logged %d forecasts -> %s", len(forecast), LOG_FILE.name)


def check(prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if not LOG_FILE.exists():
        log.warning("No predictions logged yet - run the pipeline first.")
        return pd.DataFrame()
    logdf = pd.read_csv(LOG_FILE, parse_dates=["base_date"])
    out = []
    for _, r in logdf.iterrows():
        px = prices.get(r["symbol"])
        if px is None:
            continue
        nxt = px[px.index > r["base_date"]]
        rec = r.to_dict()
        if nxt.empty:
            rec.update(status="pending", actual_date=None, actual_close=np.nan)
        else:
            act = float(nxt["close"].iloc[0])
            rec.update(status="scored", actual_date=nxt.index[0].date(), actual_close=act,
                       abs_err_pct=abs(act - r["pred_close"]) / act * 100,
                       direction_hit=bool(np.sign(np.log(act / r["base_close"])) == np.sign(r["pred_ret"])),
                       inside_band=bool(r["band_low"] <= act <= r["band_high"]))
        out.append(rec)
    res = pd.DataFrame(out)
    res.to_csv(OUTPUT / "check_report.csv", index=False)
    scored = res[res["status"] == "scored"]
    if len(scored):
        log.info("Scored %d forecasts | MAPE %.2f%% | direction hit %.0f%% | inside 68%% band %.0f%%",
                 len(scored), scored["abs_err_pct"].mean(), scored["direction_hit"].mean() * 100,
                 scored["inside_band"].mean() * 100)
    log.info("%d forecasts still waiting for the next close", (res["status"] == "pending").sum())
    return res
