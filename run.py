#!/usr/bin/env python3
"""HK + KR social-sentiment price-prediction agent.

  python run.py                 # full live run (needs APIFY_TOKEN + EXA_API_KEY; ANTHROPIC_API_KEY optional)
  python run.py --demo          # no keys: synthetic posts, real prices - see the whole pipeline in ~1 min
  python run.py --cached        # re-run analysis on cached scrape data (zero API credits)
  python run.py check           # score earlier n+1 forecasts against the real closes
"""
from __future__ import annotations

import argparse
import sys
import webbrowser

from src.config import load_settings


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="run", choices=["run", "check"])
    ap.add_argument("--demo", action="store_true", help="synthetic social/news data, real prices")
    ap.add_argument("--cached", action="store_true", help="reuse data/raw + data/cache instead of calling APIs")
    ap.add_argument("--open", action="store_true", help="open the HTML report when done")
    args = ap.parse_args()
    settings = load_settings()

    if args.command == "check":
        from src.ingest.prices import fetch_prices
        from src.model.tracker import check

        res = check(fetch_prices(settings))
        if len(res):
            cols = [c for c in ["symbol", "base_date", "base_close", "pred_close", "actual_date", "actual_close",
                                "abs_err_pct", "direction_hit", "inside_band", "status"] if c in res]
            print(res[cols].to_string(index=False))
        return 0

    from src.agent import SentimentAgent

    out = SentimentAgent(settings, demo=args.demo, use_cache=args.cached).run()
    print("\n" + "=" * 78)
    print(f"{'ticker':<11}{'price':>11}{'mentions':>10}{'sent':>7}  {'direction':<9}{'n+1':>12}  position")
    for c in sorted(out["cards"], key=lambda c: (c["exchange"], -c["mentions"])):
        print(f"{c['symbol']:<11}{c['price']:>11,.2f}{c['mentions']:>10,}{c['sentiment_score']:>+7.0f}  "
              f"{c['direction']:<9}{c['pred_close']:>12,.2f}  {c['position']['side']}")
    print("=" * 78)
    print(f"champion model: {out['champion']}   report: {out['report']}")
    if args.open:
        webbrowser.open(f"file://{out['report']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
