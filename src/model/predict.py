"""n+1 price prediction with strict walk-forward (expanding-window) out-of-sample validation.

Target: next-session log return  r_{t+1} = ln(C_{t+1} / C_t);  price forecast = C_t * exp(r_hat).

Leakage controls
  * a training row is used only if its *target date* (next session) <= the forecast date,
    so holidays/time-zone gaps between HKEX and KRX cannot leak future closes;
  * scaler + ridge alpha are re-fitted inside every training window (no global fit);
  * sentiment of day t only contains posts published before close_t (see features.aggregate).

Models compared on identical OOS days
  random_walk      r_hat = 0  (the honest baseline most models fail to beat)
  ridge_price      technical features only
  ridge_sentiment  technical + crowd + news sentiment features
  ensemble         mean of the two ridge models
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import get_logger
from src.features.aggregate import SENT_FEATURES, TECH_FEATURES

log = get_logger("model")
warnings.filterwarnings("ignore", category=RuntimeWarning)

FEATURE_SETS = {
    "ridge_price": TECH_FEATURES,
    "ridge_sentiment": TECH_FEATURES + SENT_FEATURES,
}
MODELS = ["random_walk", "ridge_price", "ridge_sentiment", "ensemble"]


def _prep(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.sort_values(["symbol", "date"]).copy()
    p["target_date"] = p.groupby("symbol")["date"].shift(-1)
    p = p.dropna(subset=TECH_FEATURES)
    return p.sort_values(["date", "symbol"]).reset_index(drop=True)


def _fit(train: pd.DataFrame, feats: list[str], alphas: list[float]):
    n_splits = 4 if len(train) > 200 else 3
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas, cv=TimeSeriesSplit(n_splits=n_splits)))
    y = train["target"].clip(-0.15, 0.15)          # winsorise fat-tail days
    model.fit(train[feats].to_numpy(), y.to_numpy())
    return model


def walk_forward(panel: pd.DataFrame, eval_days: int, min_train_days: int, alphas: list[float]) -> pd.DataFrame:
    p = _prep(panel)
    labelled = p.dropna(subset=["target", "target_date"])
    dates = np.sort(labelled["date"].unique())
    eval_dates = dates[-eval_days:]
    rows = []
    for d in eval_dates:
        train = labelled[labelled["target_date"] <= d]
        if train["date"].nunique() < min_train_days:
            continue
        test = labelled[labelled["date"] == d]
        preds = {"random_walk": np.zeros(len(test))}
        for name, feats in FEATURE_SETS.items():
            preds[name] = _fit(train, feats, alphas).predict(test[feats].to_numpy())
        preds["ensemble"] = (preds["ridge_price"] + preds["ridge_sentiment"]) / 2
        for i, (_, r) in enumerate(test.iterrows()):
            rec = {"date": d, "symbol": r["symbol"], "close": r["close"], "actual_ret": r["target"],
                   "actual_close": r["close"] * np.exp(r["target"]), "has_social": r["has_social"]}
            for m in MODELS:
                rec[f"pred_{m}"] = preds[m][i]
            rows.append(rec)
    oos = pd.DataFrame(rows)
    log.info("Walk-forward: %d OOS predictions over %d days", len(oos), oos["date"].nunique() if len(oos) else 0)
    return oos


def score_oos(oos: pd.DataFrame, subset: str = "all") -> pd.DataFrame:
    if subset == "social":
        oos = oos[oos["has_social"] > 0]
    out = []
    if oos.empty:
        return pd.DataFrame()
    mse_rw = np.mean(oos["actual_ret"] ** 2)
    for m in MODELS:
        pr = oos[f"pred_{m}"]
        err = oos["actual_ret"] - pr
        pred_close = oos["close"] * np.exp(pr)
        mape = np.mean(np.abs(oos["actual_close"] - pred_close) / oos["actual_close"]) * 100
        nz = pr.abs() > 1e-9
        hit = float((np.sign(pr[nz]) == np.sign(oos.loc[nz, "actual_ret"])).mean() * 100) if nz.any() else np.nan
        ic = (oos.groupby("date").apply(lambda g: g[f"pred_{m}"].corr(g["actual_ret"], method="spearman"))
              .dropna().mean()) if m != "random_walk" else np.nan
        pnl = np.sign(pr) * oos["actual_ret"]
        out.append({
            "model": m, "subset": subset, "n": len(oos),
            "MAPE_price_%": round(mape, 3),
            "RMSE_ret_bp": round(float(np.sqrt(np.mean(err ** 2))) * 1e4, 1),
            "skill_vs_RW_%": round((1 - np.mean(err ** 2) / mse_rw) * 100, 2),
            "hit_rate_%": round(hit, 1) if hit == hit else None,
            "IC": round(float(ic), 3) if ic == ic else None,
            "dir_pnl_bp_per_trade": round(float(pnl.mean()) * 1e4, 1),
        })
    return pd.DataFrame(out)


def forecast_next(panel: pd.DataFrame, oos: pd.DataFrame, alphas: list[float], champion: str) -> pd.DataFrame:
    """Fit on all labelled history, predict the live row (latest session) of every ticker."""
    p = _prep(panel)
    labelled = p.dropna(subset=["target", "target_date"])
    live = p.sort_values("date").groupby("symbol").tail(1)
    preds = {"random_walk": np.zeros(len(live))}
    coefs = {}
    for name, feats in FEATURE_SETS.items():
        mdl = _fit(labelled, feats, alphas)
        preds[name] = mdl.predict(live[feats].to_numpy())
        coefs[name] = dict(zip(feats, mdl[-1].coef_))
    preds["ensemble"] = (preds["ridge_price"] + preds["ridge_sentiment"]) / 2
    out = live[["symbol", "date", "close"]].copy().reset_index(drop=True)
    for m in MODELS:
        out[f"pred_ret_{m}"] = preds[m]
    out["model"] = champion
    out["pred_ret"] = out[f"pred_ret_{champion}"]
    out["pred_close"] = out["close"] * np.exp(out["pred_ret"])
    # 68% band from this ticker's OOS residuals of the champion (pooled fallback)
    resid = oos.assign(e=oos["actual_ret"] - oos[f"pred_{champion}"]) if len(oos) else None
    pooled = float(resid["e"].std()) if resid is not None and len(resid) > 5 else 0.02
    sig = []
    for s in out["symbol"]:
        e = resid[resid["symbol"] == s]["e"] if resid is not None else pd.Series(dtype=float)
        sig.append(float(e.std()) if len(e) >= 10 else pooled)
    out["sigma_ret"] = sig
    out["band_low"] = out["close"] * np.exp(out["pred_ret"] - out["sigma_ret"])
    out["band_high"] = out["close"] * np.exp(out["pred_ret"] + out["sigma_ret"])
    out.attrs["coefs"] = coefs
    return out


def pick_champion(scores: pd.DataFrame) -> str:
    s = scores[(scores["subset"] == "all") & (scores["model"] != "random_walk")]
    if s.empty:
        return "ridge_sentiment"
    best = s.sort_values("RMSE_ret_bp").iloc[0]["model"]
    return str(best)
