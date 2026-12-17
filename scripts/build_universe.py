"""Build the real-data universe for the EGT-CG portfolio experiment.

150 largest current S&P 500 constituents by market capitalization (yfinance),
restricted to stocks with complete daily adjusted closes in the window
[2023-01-01, 2026-01-01). Writes the constituent snapshot, market caps, the
selected tickers, and the price CSV consumed by ``portfolio_egt.py --source csv``.
"""

import io
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

N, START, END = 150, "2023-01-01", "2026-01-01"
out = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
out.mkdir(parents=True, exist_ok=True)

html = requests.get(
    "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    headers={"User-Agent": "Mozilla/5.0 (research script)"}, timeout=60).text
table = pd.read_html(io.StringIO(html), attrs={"id": "constituents"})[0]
table["yf"] = table["Symbol"].str.replace(".", "-", regex=False)
table.to_csv(out / "sp500_constituents_snapshot.csv", index=False)
print(len(table), "constituents", flush=True)

caps = {}
for i, sym in enumerate(table["yf"]):
    for attempt in range(3):
        try:
            caps[sym] = float(yf.Ticker(sym).fast_info["marketCap"])
            break
        except Exception as exc:  # network hiccups, missing data
            caps[sym] = float("nan")
            time.sleep(1 + attempt)
    if i % 50 == 0:
        print(i, sym, caps[sym], flush=True)
caps = pd.Series(caps, name="market_cap").sort_values(ascending=False)
caps.to_csv(out / "market_caps.csv")

prices = yf.download(list(caps.dropna().index[:220]), start=START, end=END,
                     auto_adjust=True, progress=False)["Close"]
complete = prices.dropna(axis=1, how="any")
ranked = [s for s in caps.index if s in complete.columns][:N]
assert len(ranked) == N, len(ranked)
complete[ranked].sort_index().to_csv(out / f"prices_top{N}_{START}_{END}.csv")
dropped = [s for s in caps.dropna().index[:len(ranked) + 10] if s not in complete.columns]
meta = {"n": N, "start": START, "end": END, "rows": int(len(complete)),
        "tickers": ranked, "dropped_incomplete_among_top": dropped,
        "snapshot_date": time.strftime("%F"), "yfinance": yf.__version__}
(out / "universe.json").write_text(json.dumps(meta, indent=1))
print(json.dumps({k: v for k, v in meta.items() if k != "tickers"}), ranked[:10], flush=True)
