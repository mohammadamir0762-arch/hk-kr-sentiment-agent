"""Support / resistance: swing-pivot clustering scored by touches + recency, plus classic floor pivots."""
from __future__ import annotations

import numpy as np
import pandas as pd


def atr(px: pd.DataFrame, n: int = 14) -> float:
    prev = px["close"].shift(1)
    tr = pd.concat([px["high"] - px["low"], (px["high"] - prev).abs(), (px["low"] - prev).abs()], axis=1).max(axis=1)
    return float(tr.rolling(n).mean().iloc[-1])


def floor_pivots(px: pd.DataFrame) -> dict:
    h, l, c = px["high"].iloc[-1], px["low"].iloc[-1], px["close"].iloc[-1]
    p = (h + l + c) / 3
    return {"P": p, "R1": 2 * p - l, "S1": 2 * p - h, "R2": p + (h - l), "S2": p - (h - l)}


def swing_points(px: pd.DataFrame, k: int = 3) -> list[tuple[pd.Timestamp, float]]:
    """Fractal highs/lows: bar is the max/min of the k bars on each side."""
    pts = []
    hi, lo = px["high"].to_numpy(), px["low"].to_numpy()
    for i in range(k, len(px) - k):
        if hi[i] == hi[i - k:i + k + 1].max():
            pts.append((px.index[i], float(hi[i])))
        if lo[i] == lo[i - k:i + k + 1].min():
            pts.append((px.index[i], float(lo[i])))
    return pts


def sr_levels(px: pd.DataFrame, lookback: int = 180, max_levels: int = 3) -> dict:
    px = px.tail(lookback)
    last = float(px["close"].iloc[-1])
    a = atr(px)
    tol = max(0.6 * a, last * 0.004)
    pts = swing_points(px)
    # also treat recent extreme high/low as levels
    pts += [(px["high"].idxmax(), float(px["high"].max())), (px["low"].idxmin(), float(px["low"].min()))]
    pts.sort(key=lambda x: x[1])

    clusters: list[list[tuple[pd.Timestamp, float]]] = []
    for p in pts:
        if clusters and abs(p[1] - np.mean([q[1] for q in clusters[-1]])) <= tol:
            clusters[-1].append(p)
        else:
            clusters.append([p])

    end = px.index[-1]
    levels = []
    for c in clusters:
        price = float(np.mean([q[1] for q in c]))
        recency = max(np.exp(-(end - q[0]).days / 90) for q in c)
        levels.append({"price": round(price, 4), "touches": len(c), "strength": round(len(c) * (0.5 + recency), 2)})

    supports = sorted([lv for lv in levels if lv["price"] < last - 0.1 * a], key=lambda x: -x["price"])
    resists = sorted([lv for lv in levels if lv["price"] > last + 0.1 * a], key=lambda x: x["price"])
    # keep the nearest, but skip very weak single-touch noise when stronger ones exist close by
    supports = supports[:max_levels]
    resists = resists[:max_levels]
    if not supports:
        supports = [{"price": round(floor_pivots(px)["S1"], 4), "touches": 0, "strength": 0.5}]
    if not resists:
        resists = [{"price": round(floor_pivots(px)["R1"], 4), "touches": 0, "strength": 0.5}]
    return {"supports": supports, "resistances": resists, "pivots": {k: round(v, 4) for k, v in floor_pivots(px).items()},
            "atr": round(a, 4)}
