"""Self-contained visual HTML report (Plotly via CDN, no server needed)."""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from src.config import Settings

BG, PANEL, GRID, TEXT, MUTED = "#0b1020", "#121933", "#22305a", "#e6ebff", "#8f9bc4"
GREEN, RED, AMBER, BLUE = "#22c55e", "#ef4444", "#f59e0b", "#60a5fa"
DIR_COLOR = {"BULLISH": GREEN, "BEARISH": RED, "NEUTRAL": AMBER}

LAYOUT = dict(paper_bgcolor=PANEL, plot_bgcolor=PANEL, font=dict(color=TEXT, family="Inter, system-ui, sans-serif", size=12),
              margin=dict(l=50, r=20, t=40, b=40), xaxis=dict(gridcolor=GRID, zeroline=False),
              yaxis=dict(gridcolor=GRID, zeroline=False), legend=dict(bgcolor="rgba(0,0,0,0)"))


def _div(fig: go.Figure, height: int = 380) -> str:
    fig.update_layout(**LAYOUT, height=height)
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, config={"displayModeBar": False, "responsive": True})


def _e(x) -> str:
    return html.escape(str(x)) if x is not None else ""


def _fmt(x, d=None):
    """Price-aware formatting: 1,224,000 · 342.00 · 24.16 · 0.123"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if d is None:
        d = 0 if abs(x) >= 1000 else 2 if abs(x) >= 1 else 3
    return f"{x:,.{d}f}"


# ---------------------------------------------------------------------------- charts
def bubble_chart(cards: list[dict]) -> str:
    fig = go.Figure()
    for d, col in DIR_COLOR.items():
        cs = [c for c in cards if c["direction"] == d]
        if not cs:
            continue
        fig.add_trace(go.Scatter(
            x=[c["sentiment_score"] for c in cs], y=[max(c["mentions"], 1) for c in cs],
            mode="markers+text", text=[c["symbol"] for c in cs], textposition="top center", name=d,
            marker=dict(size=[18 + 40 * np.sqrt(c["engagement"] / max(1, max(x["engagement"] for x in cards))) for c in cs],
                        color=col, opacity=0.75, line=dict(color="white", width=1)),
            hovertemplate="%{text}<br>sentiment %{x:.0f}<br>mentions %{y}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=MUTED, dash="dot"))
    fig.update_layout(title="Crowd map: mentions vs sentiment (bubble = engagement)")
    fig.update_xaxes(title="sentiment score (-100 … +100)")
    fig.update_yaxes(title="mentions (10d)", type="log")
    return _div(fig, 380)


def heatmap(cards: list[dict]) -> str:
    days = sorted({d["day"] for c in cards for d in c["daily"]})
    if not days:
        return "<p class='muted'>No social data.</p>"
    z, txt, ys = [], [], []
    for c in cards:
        m = {d["day"]: d for d in c["daily"]}
        z.append([m[d]["sentiment"] if d in m else None for d in days])
        txt.append([str(m[d]["mentions"]) if d in m else "" for d in days])
        ys.append(c["symbol"])
    fig = go.Figure(go.Heatmap(z=z, x=days, y=ys, text=txt, texttemplate="%{text}", zmid=0, zmin=-0.6, zmax=0.6,
                               colorscale=[[0, RED], [0.5, "#1f2a4d"], [1, GREEN]],
                               colorbar=dict(title="sent."), hovertemplate="%{y} %{x}<br>sentiment %{z:.2f}<br>mentions %{text}<extra></extra>"))
    fig.update_layout(title="Daily crowd sentiment (cell text = mentions)")
    return _div(fig, 300)


def ticker_chart(px: pd.DataFrame, c: dict) -> str:
    px = px.tail(45)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.04)
    fig.add_trace(go.Candlestick(x=px.index, open=px["open"], high=px["high"], low=px["low"], close=px["close"],
                                 increasing_line_color=GREEN, decreasing_line_color=RED, name="price", showlegend=False), 1, 1)
    for s in c["supports"][:2]:
        fig.add_hline(y=s["price"], line=dict(color=GREEN, width=1, dash="dash"), row=1, col=1,
                      annotation_text=f"S {_fmt(s['price'])}", annotation_font_color=GREEN, annotation_position="bottom left")
    for r in c["resistances"][:2]:
        fig.add_hline(y=r["price"], line=dict(color=RED, width=1, dash="dash"), row=1, col=1,
                      annotation_text=f"R {_fmt(r['price'])}", annotation_font_color=RED, annotation_position="top left")
    nxt = px.index[-1] + pd.offsets.BDay(1)
    col = DIR_COLOR[c["direction"]]
    fig.add_trace(go.Scatter(x=[px.index[-1], nxt], y=[c["price"], c["pred_close"]], mode="lines+markers",
                             line=dict(color=col, dash="dot"), marker=dict(size=[0, 11], symbol="star", color=col),
                             error_y=dict(type="data", symmetric=False, array=[0, c["band_high"] - c["pred_close"]],
                                          arrayminus=[0, c["pred_close"] - c["band_low"]], color=col),
                             name="n+1 forecast", hovertemplate="forecast %{y:,.2f}<extra></extra>"), 1, 1)
    if c["daily"]:
        d = pd.DataFrame(c["daily"])
        d["day"] = pd.to_datetime(d["day"])
        fig.add_trace(go.Bar(x=d["day"], y=d["mentions"], marker_color=[GREEN if s > 0.05 else RED if s < -0.05 else AMBER for s in d["sentiment"]],
                             name="mentions", showlegend=False, hovertemplate="%{x|%b %d}: %{y} posts<extra></extra>"), 2, 1)
    fig.update_layout(xaxis_rangeslider_visible=False, showlegend=False, margin=dict(l=45, r=10, t=10, b=25))
    fig.update_xaxes(gridcolor=GRID, rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_yaxes(gridcolor=GRID)
    fig.update_layout(**{k: v for k, v in LAYOUT.items() if k not in ("margin", "xaxis", "yaxis")}, height=330)
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, config={"displayModeBar": False, "responsive": True})


def pnl_chart(oos: pd.DataFrame) -> str:
    if oos.empty:
        return ""
    fig = go.Figure()
    colors = {"ridge_price": BLUE, "ridge_sentiment": GREEN, "ensemble": AMBER}
    for m, col in colors.items():
        daily = oos.assign(p=np.sign(oos[f"pred_{m}"]) * oos["actual_ret"]).groupby("date")["p"].mean()
        fig.add_trace(go.Scatter(x=daily.index, y=daily.cumsum() * 100, name=m, line=dict(color=col, width=2)))
    fig.add_hline(y=0, line=dict(color=MUTED, dash="dot"))
    fig.update_layout(title="OOS: cumulative return of trading predicted direction (no costs)")
    fig.update_yaxes(title="cum. %")
    return _div(fig, 340)


def scatter_chart(oos: pd.DataFrame, champion: str) -> str:
    if oos.empty:
        return ""
    fig = go.Figure(go.Scatter(x=oos[f"pred_{champion}"] * 100, y=oos["actual_ret"] * 100, mode="markers",
                               text=oos["symbol"], marker=dict(color=BLUE, opacity=0.55, size=6),
                               hovertemplate="%{text}<br>pred %{x:.2f}%<br>actual %{y:.2f}%<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=MUTED, dash="dot"))
    fig.add_vline(x=0, line=dict(color=MUTED, dash="dot"))
    fig.update_layout(title=f"Predicted vs actual next-day return ({champion}, OOS)")
    fig.update_xaxes(title="predicted %")
    fig.update_yaxes(title="actual %")
    return _div(fig, 340)


# ---------------------------------------------------------------------------- html pieces
def _sent_bar(score: float) -> str:
    w = min(50, abs(score) / 2)
    side = "left:50%" if score >= 0 else f"left:{50 - w}%"
    col = GREEN if score >= 0 else RED
    return (f"<div class='sbar'><div class='mid'></div><div style='position:absolute;{side};width:{w}%;"
            f"height:100%;background:{col};border-radius:3px'></div></div><span class='num'>{score:+.0f}</span>")


def _badge(direction: str) -> str:
    return f"<span class='badge' style='background:{DIR_COLOR[direction]}22;color:{DIR_COLOR[direction]};border-color:{DIR_COLOR[direction]}'>{direction}</span>"


def leaderboard(cards: list[dict]) -> str:
    rows = []
    for i, c in enumerate(cards, 1):
        src = " · ".join(f"{k} {v}" for k, v in c["mentions_by_source"].items()) or "–"
        p = c["position"]
        pos = _e(p["side"]) + (f"<div class='muted small'>SL {_fmt(p['stop'])} · TP {_fmt(p['target'])} · R:R {p['rr']}</div>" if p["stop"] else "")
        chg_col = GREEN if c["change_pct"] >= 0 else RED
        prc = GREEN if c["pred_ret_pct"] >= 0 else RED
        rows.append(f"""<tr>
<td class='rank'>{i}</td>
<td><b>{_e(c['symbol'])}</b><div class='muted small'>{_e(c['name'])}</div></td>
<td class='r'>{_fmt(c['price'])}<div class='small' style='color:{chg_col}'>{c['change_pct']:+.2f}%</div></td>
<td class='r'><b>{c['mentions']:,}</b><div class='muted small'>{_e(src)}</div></td>
<td style='min-width:150px'>{_sent_bar(c['sentiment_score'])}<div class='muted small'>{_e(c['sentiment_label'])} · news {c['news_sentiment']:+.2f} ({c['news_count']})</div></td>
<td>{_badge(c['direction'])}<div class='muted small'>conviction {c['conviction']:.2f}</div></td>
<td class='r'>{_fmt(c['pred_close'])}<div class='small' style='color:{prc}'>{c['pred_ret_pct']:+.2f}%</div><div class='muted small'>{_fmt(c['band_low'])} – {_fmt(c['band_high'])}</div></td>
<td>{pos}</td>
<td class='small'><span style='color:{GREEN}'>S {_fmt(c['supports'][0]['price'])}</span><br><span style='color:{RED}'>R {_fmt(c['resistances'][0]['price'])}</span></td>
</tr>""")
    return f"""<table class='lb'><thead><tr><th>#</th><th>Ticker</th><th class='r'>Price</th><th class='r'>Mentions</th>
<th>Sentiment</th><th>Direction</th><th class='r'>n+1 forecast</th><th>Position</th><th>S / R</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>"""


def card_html(c: dict, chart: str) -> str:
    flags = "".join(f"<span class='chip' title='{_e(d)}'>⚑ {_e(f)}<span class='muted'> – {_e(d)}</span></span>" for f, d in c["flags"]) or "<span class='muted small'>No special flags</span>"
    posts = "".join(
        f"<li><span class='pill' style='color:{GREEN if p['sentiment'] > 0 else RED if p['sentiment'] < 0 else AMBER}'>{p['sentiment']:+.2f}</span> "
        f"<span class='muted small'>{_e(p['source'])} · {_e(p['time'])}</span><br>{_e(p['text'])}"
        + (f"<br><i class='muted small'>EN: {_e(p['gist_en'])}</i>" if p.get("gist_en") else "") + "</li>"
        for p in c["top_posts"]) or "<li class='muted'>No posts</li>"
    news = "".join(f"<li><span class='pill'>{n['sentiment']:+.2f}</span> <a href='{_e(n['url'])}' target='_blank'>{_e(n['title'])}</a> <span class='muted small'>{_e(n['domain'])}</span></li>"
                   for n in c["top_news"]) or "<li class='muted'>No news in window</li>"
    p = c["position"]
    lv = " · ".join(f"{_fmt(s['price'])} ({s['touches']}×)" for s in c["supports"])
    lr = " · ".join(f"{_fmt(s['price'])} ({s['touches']}×)" for s in c["resistances"])
    return f"""<div class='card'>
<div class='card-h'><div><span class='tk'>{_e(c['symbol'])}</span> <span class='muted'>{_e(c['name'])}</span></div>{_badge(c['direction'])}</div>
<div class='stats'>
 <div><span class='muted small'>Price ({_e(c['currency'])})</span><b>{_fmt(c['price'])}</b></div>
 <div><span class='muted small'>n+1 forecast</span><b>{_fmt(c['pred_close'])}</b></div>
 <div><span class='muted small'>Sentiment</span><b>{c['sentiment_score']:+.0f}</b></div>
 <div><span class='muted small'>Momentum (3d)</span><b>{c['sentiment_momentum']:+.2f}</b></div>
 <div><span class='muted small'>Position</span><b>{_e(p['side'])}</b></div>
 <div><span class='muted small'>Size</span><b>{(str(p['size_pct_equity']) + '%') if p['size_pct_equity'] else '–'}</b></div>
</div>
{chart}
<div class='thesis'><b>Thesis.</b> {_e(c['thesis'])}<br><b>Key risk.</b> {_e(c['key_risk'])}</div>
<div class='small'><span style='color:{GREEN}'>Supports:</span> {lv}<br><span style='color:{RED}'>Resistances:</span> {lr}<br>
<span class='muted'>Pivots P {_fmt(c['pivots']['P'])} · ATR {_fmt(c['atr'])}{(' · entry ' + _fmt(p['entry']) + ' · stop ' + _fmt(p['stop']) + ' · target ' + _fmt(p['target'])) if p['stop'] else ''}</span></div>
<div class='flags'>{flags}</div>
<details><summary>Top crowd posts</summary><ul class='posts'>{posts}</ul></details>
<details><summary>Latest news (Exa)</summary><ul class='posts'>{news}</ul></details>
</div>"""


def metrics_table(scores: pd.DataFrame, champion: str) -> str:
    if scores.empty:
        return "<p class='muted'>Not enough history for walk-forward validation.</p>"
    head = "".join(f"<th>{_e(c)}</th>" for c in scores.columns)
    body = ""
    for _, r in scores.iterrows():
        cls = " class='champ'" if r["model"] == champion and r["subset"] == "all" else ""
        body += f"<tr{cls}>" + "".join(f"<td>{_e(v) if v is not None and v == v else '–'}</td>" for v in r.values) + "</tr>"
    return f"<table class='mt'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


CSS = f"""
*{{box-sizing:border-box}} body{{margin:0;background:{BG};color:{TEXT};font-family:Inter,system-ui,-apple-system,Segoe UI,sans-serif;font-size:14px;line-height:1.45}}
a{{color:{BLUE};text-decoration:none}} .wrap{{max-width:1320px;margin:0 auto;padding:28px}}
h1{{font-size:28px;margin:0}} h2{{font-size:20px;margin:36px 0 12px;border-left:4px solid {BLUE};padding-left:10px}} h3{{margin:18px 0 8px}}
.muted{{color:{MUTED}}} .small{{font-size:12px}} .r{{text-align:right}}
.hero{{display:flex;justify-content:space-between;align-items:flex-end;gap:20px;flex-wrap:wrap}}
.mode{{padding:4px 10px;border-radius:999px;font-weight:700;font-size:12px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:22px 0}}
.kpi{{background:{PANEL};border:1px solid {GRID};border-radius:12px;padding:14px}} .kpi b{{display:block;font-size:22px;margin-top:4px}}
.panel{{background:{PANEL};border:1px solid {GRID};border-radius:12px;padding:16px;margin:12px 0}}
.grid2{{display:grid;grid-template-columns:1.2fr 1fr;gap:14px}} @media(max-width:900px){{.grid2{{grid-template-columns:1fr}}}}
table{{width:100%;border-collapse:collapse}} th{{text-align:left;color:{MUTED};font-weight:600;font-size:12px;border-bottom:1px solid {GRID};padding:8px 6px}}
td{{border-bottom:1px solid {GRID}55;padding:9px 6px;vertical-align:top}} .lb tr:hover{{background:#18224a}} .rank{{color:{MUTED};font-weight:700}}
.badge{{border:1px solid;border-radius:6px;padding:2px 8px;font-weight:700;font-size:11px;letter-spacing:.5px}}
.sbar{{position:relative;display:inline-block;width:110px;height:10px;background:#1f2a4d;border-radius:3px;vertical-align:middle}}
.sbar .mid{{position:absolute;left:50%;top:-2px;width:1px;height:14px;background:{MUTED}}} .num{{margin-left:8px;font-weight:700}}
.cards{{display:grid;grid-template-columns:repeat(auto-fill,minmax(600px,1fr));gap:14px}} @media(max-width:700px){{.cards{{grid-template-columns:1fr}}}}
.card{{background:{PANEL};border:1px solid {GRID};border-radius:12px;padding:14px}} .card-h{{display:flex;justify-content:space-between;align-items:center}}
.tk{{font-size:18px;font-weight:800}} .stats{{display:grid;grid-template-columns:repeat(6,1fr);gap:8px;margin:10px 0}}
.stats div{{background:#0e1530;border-radius:8px;padding:8px}} .stats b{{display:block;font-size:15px}}
.thesis{{background:#0e1530;border-left:3px solid {BLUE};padding:10px;border-radius:6px;margin:8px 0}}
.flags{{margin:8px 0;display:flex;flex-wrap:wrap;gap:6px}} .chip{{background:#2a1f05;color:{AMBER};border:1px solid {AMBER}55;border-radius:999px;padding:3px 10px;font-size:12px}}
details{{margin-top:6px}} summary{{cursor:pointer;color:{BLUE}}} .posts{{padding-left:16px}} .posts li{{margin:6px 0}}
.pill{{font-weight:700;font-size:12px}} .mt td,.mt th{{font-size:12px}} .champ{{background:#123018}}
.flow{{display:flex;flex-wrap:wrap;gap:8px;align-items:center}} .step{{background:#0e1530;border:1px solid {GRID};border-radius:8px;padding:8px 12px}}
.arrow{{color:{MUTED}}} code{{background:#0e1530;padding:1px 5px;border-radius:4px}}
.summary{{font-size:15px}}
"""


def build_report(settings: Settings, cards: list[dict], prices: dict, oos: pd.DataFrame, scores: pd.DataFrame,
                 champion: str, meta: dict, theses: dict, out_path) -> None:
    demo = meta["demo"]
    mode = (f"<span class='mode' style='background:{AMBER};color:#000'>DEMO DATA – synthetic posts, real prices</span>" if demo
            else f"<span class='mode' style='background:{GREEN};color:#000'>LIVE DATA</span>")
    champ_all = scores[(scores["model"] == champion) & (scores["subset"] == "all")] if not scores.empty else pd.DataFrame()
    hit = champ_all["hit_rate_%"].iloc[0] if len(champ_all) else None
    skill = champ_all["skill_vs_RW_%"].iloc[0] if len(champ_all) else None

    kpis = [("Tickers", len(cards)), ("Social posts analysed", f"{meta['n_posts']:,}"), ("News articles (Exa)", f"{meta['n_news']:,}"),
            ("Sentiment engine", meta["engine"]), ("Champion model", champion),
            ("OOS hit rate", f"{hit}%" if hit is not None else "–"), ("OOS skill vs random walk", f"{skill:+.2f}%" if skill is not None else "–")]
    kpi_html = "".join(f"<div class='kpi'><span class='muted small'>{_e(k)}</span><b>{_e(v)}</b></div>" for k, v in kpis)

    sections = ""
    for code, ex in settings.exchanges.items():
        cs = [c for c in cards if c["exchange"] == code]
        cs.sort(key=lambda c: (-c["mentions"], -c["sentiment_score"]))
        summ = theses.get(code, {}).get("market_summary") or meta["summaries"].get(code, "")
        charts = "".join(card_html(c, ticker_chart(prices[c["symbol"]], c)) for c in cs)
        sections += f"""
<h2>{_e(ex.name)} <span class='muted small'>· sources: {_e(', '.join(ex.social_sources))} + Exa news · prices in {_e(ex.currency)}</span></h2>
<div class='panel summary'>{_e(summ)}</div>
<div class='panel'><h3 style='margin-top:0'>Leaderboard – sorted by social mentions, then sentiment</h3>{leaderboard(cs)}</div>
<div class='grid2'><div class='panel'>{bubble_chart(cs)}</div><div class='panel'>{heatmap(cs)}</div></div>
<div class='cards'>{charts}</div>"""

    scores_social = scores[scores["subset"] == "social"] if not scores.empty else scores
    warn = ""
    if skill is not None and skill <= 0:
        warn = (f"<p style='color:{AMBER}'>⚠ No learned model beat the random walk out-of-sample in this window "
                f"(champion skill {skill:+.2f}%). Treat n+1 price forecasts as ≈ unchanged price ± the band; "
                "direction calls then rest mainly on the crowd/news read. Reporting this instead of hiding it is deliberate.</p>")
    model_html = f"""
<h2>Does it work? Walk-forward out-of-sample validation</h2>
<div class='panel'>
<p>Every forecast below was made <b>only with data available at that day's close</b> (expanding window, model
re-fitted daily, scaler and regularisation chosen inside each window). Baseline is the random walk
(tomorrow = today), which most daily price models fail to beat. <b>skill_vs_RW</b> &gt; 0 means lower squared error than the random walk.
The <b>social</b> rows score only days where 10-day crowd data existed.</p>
{metrics_table(scores, champion)}
{warn}
<p class='muted small'>Champion (lowest OOS RMSE, highlighted) is used for the live n+1 forecast. 68% bands come from each ticker's own OOS residuals.
{'' if len(scores_social) else 'Social-window rows need at least a few overlapping days of social data and labelled targets.'}</p>
</div>
<div class='grid2'><div class='panel'>{pnl_chart(oos)}</div><div class='panel'>{scatter_chart(oos, champion)}</div></div>"""

    method = f"""
<h2>How it works</h2>
<div class='panel'>
<div class='flow'>
<div class='step'>Apify actors<br><span class='muted small'>Telegram · Naver 종목토론실 · Moomoo</span></div><span class='arrow'>→</span>
<div class='step'>Exa news<br><span class='muted small'>{settings['news_history_days']}d history</span></div><span class='arrow'>→</span>
<div class='step'>UTC alignment<br><span class='muted small'>post → session close</span></div><span class='arrow'>→</span>
<div class='step'>Hybrid sentiment<br><span class='muted small'>lexicon 100% + Claude sample</span></div><span class='arrow'>→</span>
<div class='step'>Daily features<br><span class='muted small'>crowd · news · technicals</span></div><span class='arrow'>→</span>
<div class='step'>Walk-forward ridge<br><span class='muted small'>vs random walk</span></div><span class='arrow'>→</span>
<div class='step'>Signals<br><span class='muted small'>direction · position · S/R</span></div>
</div>
<ul>
<li><b>Leakage-safe alignment:</b> a post belongs to session <i>t</i> iff <code>close(t-1) &lt; time_utc ≤ close(t)</code>; HKEX closes 08:00 UTC, KRX 06:30 UTC.</li>
<li><b>Influence weighting:</b> <code>w = 1 + ln(1+engagement) + 0.25·ln(1+followers)</code>, ×1.5 for Naver <i>verified shareholders</i>, × LLM relevance (spam ≈ 0).</li>
<li><b>Support/resistance:</b> fractal swing highs/lows clustered within 0.6 ATR, ranked by touches × recency; floor pivots as backup.</li>
<li><b>Position:</b> stop beyond the nearest level ± {settings['risk']['atr_stop_mult']} ATR, target at next opposite level, trade only if R:R ≥ 1.2, size = {settings['risk']['account_risk_pct']}% equity risk / stop distance (cap 25%).</li>
<li><b>Honest limits:</b> 10 days of social data is a short sample, so sentiment coefficients are noisy; results are research, not investment advice. Short = short or hedge where the market allows it.</li>
</ul>
<p class='muted small'>Generated {meta['generated']} · run id {meta['run_id']} · Apify actors: {_e(', '.join(sorted(set(settings['apify']['actors'].values()))))}</p>
</div>"""

    doc = f"""<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>HK + KR Sentiment Agent – report</title>
<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>{CSS}</style></head>
<body><div class='wrap'>
<div class='hero'><div><h1>HK + KR Social-Sentiment Price Agent</h1>
<div class='muted'>Hang Seng (HKEX) &amp; KOSPI (KRX) · 10 tickers · 10-day crowd + news window · next-session (n+1) forecasts</div></div>{mode}</div>
<div class='kpis'>{kpi_html}</div>
{sections}
{model_html}
{method}
</div></body></html>"""
    out_path.write_text(doc, encoding="utf-8")
