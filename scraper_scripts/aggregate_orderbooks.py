#!/usr/bin/env python3
"""
Aggregate Bybit orderbook .zip files -> daily 1s CSVs.
If a file is broken, delete it automatically.
"""

import json, zipfile, os
from pathlib import Path
import pandas as pd
import numpy as np
import math
from tqdm import tqdm

TOP_N = 10
DEPTH_PCTS = [0.001, 0.002, 0.005]
EPS = 1e-9

# --- functions from previous script but trimmed ---
def ts_to_seconds(ts):
    try:
        ts = int(ts)
    except Exception:
        return None
    s = str(abs(ts))
    L = len(s)
    if L >= 16: return ts // 1_000_000_000
    if L >= 13: return ts // 1000
    if L >= 10: return ts
    return ts

def safe_float(x):
    try: return float(x)
    except: return np.nan

def normalize_levels(levels):
    out = []
    if not isinstance(levels, (list, tuple)): return out
    for lvl in levels:
        if not isinstance(lvl, (list, tuple)) or len(lvl) < 2: continue
        p = safe_float(lvl[0]); s = safe_float(lvl[1])
        if math.isnan(p) or math.isnan(s): continue
        out.append((p, s))
    return out

def process_msg(msg, top_n=TOP_N):
    data = msg.get('data') or {}
    ts_raw = msg.get('ts') or data.get('ts') or data.get('timestamp')
    ts = ts_to_seconds(ts_raw)
    if ts is None: return None
    bids = normalize_levels(data.get('b') or data.get('bids') or [])
    asks = normalize_levels(data.get('a') or data.get('asks') or [])
    if (not bids) and (not asks): return None

    best_bid_price = bids[0][0] if bids else np.nan
    best_bid_size = bids[0][1] if bids else 0.0
    best_ask_price = asks[0][0] if asks else np.nan
    best_ask_size = asks[0][1] if asks else 0.0
    spread = (best_ask_price - best_bid_price) if not (math.isnan(best_bid_price) or math.isnan(best_ask_price)) else np.nan
    mid = (best_ask_price + best_bid_price) / 2.0 if not (math.isnan(best_bid_price) or math.isnan(best_ask_price)) else np.nan

    bids_top = bids[:top_n]
    asks_top = asks[:top_n]
    bid_vol_topN = sum(s for (_, s) in bids_top)
    ask_vol_topN = sum(s for (_, s) in asks_top)
    imbalance_topN = (bid_vol_topN - ask_vol_topN) / (bid_vol_topN + ask_vol_topN + EPS)

    return {
        'timestamp': ts,
        'best_bid_price': best_bid_price,
        'best_bid_size': best_bid_size,
        'best_ask_price': best_ask_price,
        'best_ask_size': best_ask_size,
        'spread': spread,
        'mid': mid,
        'bid_vol_topN': bid_vol_topN,
        'ask_vol_topN': ask_vol_topN,
        'imbalance_topN': imbalance_topN,
    }

def process_zip_file(zip_path):
    rows = []
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            with z.open(name) as f:
                for raw in f:
                    try:
                        s = raw.decode('utf8', errors='replace').strip()
                        if not s: continue
                        parsed = json.loads(s)
                    except:
                        continue
                    # handle list or single
                    if isinstance(parsed, list):
                        for m in parsed:
                            out = process_msg(m)
                            if out: rows.append(out)
                    else:
                        out = process_msg(parsed)
                        if out: rows.append(out)
    return rows

def aggregate_to_1s(rows):
    if not rows: return pd.DataFrame()
    df = pd.DataFrame(rows)
    agg = df.groupby('timestamp').agg({
        'best_bid_price': 'last',
        'best_bid_size': 'last',
        'best_ask_price': 'last',
        'best_ask_size': 'last',
        'spread': 'mean',
        'mid': 'mean',
        'bid_vol_topN': 'mean',
        'ask_vol_topN': 'mean',
        'imbalance_topN': 'mean'
    }).reset_index()
    return agg

# --- main ---
input_dir = Path('../orderbook_history/future/BTCUSDT')
files = sorted(input_dir.glob('*.zip'))

for f in tqdm(files, desc="files"):
    # extract date from filename
    # e.g. 2023-06-13_BTCUSDT_ob500.data.zip
    base = f.name.split('_')[0]  # '2023-06-13'
    out_name = f"{base}_BTCUSDT_orderbooks_1s.csv"
    out_path = Path('../datasets/orderbook_history/future/BTCUSDT') / out_name
    if out_path.exists():
        print(f"Skipping {f} -> {out_path} already exists")
        continue
    try:
        rows = process_zip_file(f)
    except zipfile.BadZipFile:
        print(f"Bad zip file {f}, deleting…")
        os.remove(f)
        continue
    except Exception as e:
        print(f"Error processing {f}: {e}, deleting file…")
        os.remove(f)
        continue

    agg_df = aggregate_to_1s(rows)
    if not agg_df.empty:
        agg_df.to_csv(out_path, index=False)
        print(f"Wrote {out_path}")
    else:
        print(f"No data from {f}")
