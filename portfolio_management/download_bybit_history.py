import time
import requests
import pandas as pd
from datetime import datetime, timedelta, timezone

SPOT_BASE = "https://api.binance.com"
FUTURES_BASE = "https://fapi.binance.com"
COINGECKO_BASE = "https://api.coingecko.com/api/v3"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "crypto-pm-research"})


# ---------- HTTP ----------

def get_json(url, params=None, max_retries=5, sleep_base=1.0):
    last_err = ""
    for i in range(max_retries):
        r = SESSION.get(url, params=params, timeout=15)
        if r.status_code == 200:
            return r.json()

        try:
            j = r.json()
            code = j.get("code")
            msg = j.get("msg", "")
        except Exception:
            code = None
            msg = r.text

        last_err = f"{r.status_code} {code} {msg}"

        # не ретраим заведомо плохие параметры
        if code in (-1130, -1128, -1100):
            break

        wait = sleep_base * (i + 1)
        print(f"[WARN] {url} -> {last_err}, retry {i+1}/{max_retries} in {wait:.1f}s")
        time.sleep(wait)

    raise RuntimeError(f"Failed: {url} {last_err}")


# ---------- Universe: top-100 mcap ∩ Binance PERP ----------

def get_binance_usdt_perp_info():
    info = get_json(f"{FUTURES_BASE}/fapi/v1/exchangeInfo")
    perps = [
        {
            "symbol": s["symbol"],
            "base": s["baseAsset"],
            "quote": s["quoteAsset"],
            "contractType": s["contractType"],
            "status": s["status"],
        }
        for s in info["symbols"]
        if s.get("contractType") == "PERPETUAL"
        and s.get("quoteAsset") == "USDT"
        and s.get("status") == "TRADING"
    ]
    return perps


def get_top100_by_mcap_from_coingecko():
    # top N по mcap (symbol в нижнем регистре)
    data = get_json(
        f"{COINGECKO_BASE}/coins/markets",
        params={
            "vs_currency": "usd",
            "order": "market_cap_desc",
            "per_page": 250,
            "page": 1,
            "sparkline": "false",
        },
    )
    # берём top-100
    top = data[:100]
    # вернём symbol (ticker) в верхнем регистре
    return [c["symbol"].upper() for c in top]


def build_perp_universe_top_mcap(
    max_names=100,
    min_history_days=365 * 4,
    days_back=365 * 4,
):
    """
    1) топ-100 mcap (CoinGecko)
    2) ∩ Binance USDT-M perp
    3) фильтр по доступной истории: >= min_history_days (по дневным klines)
    """
    perps = get_binance_usdt_perp_info()
    top_mcap_symbols = set(get_top100_by_mcap_from_coingecko())

    # кандидаты: perps, чьи baseAsset в топ-100 mcap
    candidates = [p for p in perps if p["base"] in top_mcap_symbols]
    print(f"[INFO] Top-mcap ∩ PERP candidates: {len(candidates)}")

    # проверим историю по дневным свечам и оставим тех, у кого хватает
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days_back)
    start_ts = int(start.timestamp() * 1000)
    end_ts = int(end.timestamp() * 1000)

    universe = []
    for c in candidates:
        sym = c["symbol"]
        try:
            rows = fetch_klines_raw(sym, "1d", start_ts, end_ts, limit=1500)
        except Exception as e:
            print(f"[WARN] {sym} 1d history fetch failed: {e}")
            continue

        if not rows:
            continue

        first_ts = rows[0][0]
        last_ts = rows[-1][0]
        days_covered = (last_ts - first_ts) / (1000 * 60 * 60 * 24)

        if days_covered + 1 >= min_history_days * 0.9:
            universe.append(sym)
        else:
            # опционально выводим, если не хватает:
            # print(f"[SKIP] {sym}: only {days_covered:.0f} days")
            pass

        if len(universe) >= max_names:
            break

    print(f"[INFO] Final universe size (>= {min_history_days}d history): {len(universe)}")
    return sorted(universe)


# ---------- Klines / Funding / OI ----------

def fetch_klines_raw(symbol, interval, start_ts, end_ts, limit=1000):
    url = f"{FUTURES_BASE}/fapi/v1/klines"
    all_rows = []
    cur = start_ts

    while cur < end_ts:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cur,
            "endTime": end_ts,
            "limit": limit,
        }
        data = get_json(url, params=params)
        if not data:
            break

        all_rows.extend(data)

        last_open = data[-1][0]
        next_ts = last_open + 1
        if next_ts <= cur:
            break
        cur = next_ts

        time.sleep(0.02)
        if len(data) < limit:
            break

    return all_rows


def klines_to_df(rows, symbol):
    if not rows:
        return pd.DataFrame()

    cols = [
        "open_time","open","high","low","close","volume",
        "close_time","quote_volume","trades",
        "taker_base","taker_quote","ignore"
    ]
    # ограничим по длине строки (иногда Binance добавляет меньше полей)
    df = pd.DataFrame(rows, columns=cols[:len(rows[0])])
    df["symbol"] = symbol

    if "open_time" in df:
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    if "close_time" in df:
        df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)

    num_cols = [c for c in ["open","high","low","close","volume",
                            "quote_volume","taker_base","taker_quote"]
                if c in df.columns]
    df[num_cols] = df[num_cols].astype(float)

    return df


def fetch_funding(symbol, start_ts, end_ts, limit=1000):
    url = f"{FUTURES_BASE}/fapi/v1/fundingRate"
    all_rows = []
    cur = start_ts

    while cur < end_ts:
        params = {
            "symbol": symbol,
            "startTime": cur,
            "endTime": end_ts,
            "limit": limit,
        }
        data = get_json(url, params=params)
        if not data:
            break

        all_rows.extend(data)

        last_time = data[-1]["fundingTime"]
        next_ts = last_time + 1
        if next_ts <= cur:
            break
        cur = next_ts

        time.sleep(0.02)
        if len(data) < limit:
            break

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df["fundingTime"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
    df["fundingRate"] = pd.to_numeric(df["fundingRate"], errors="coerce")
    df["symbol"] = symbol
    return df[["symbol", "fundingTime", "fundingRate"]]


def fetch_open_interest_hist(
    symbol,
    period="4h",
    limit=500,
):
    """
    Берём последние limit точек по OI.
    Для долгой истории бинанс всё равно ограничен, так что это "по возможности".
    """
    url = f"{FUTURES_BASE}/futures/data/openInterestHist"
    params = {
        "symbol": symbol,
        "period": period,
        "limit": limit,
    }
    try:
        data = get_json(url, params=params)
    except RuntimeError as e:
        # если бинанс ругается на параметры — просто не берём OI для этого символа
        print(f"[WARN] {symbol} OI fetch failed: {e}")
        return pd.DataFrame()

    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    ts_col = "timestamp" if "timestamp" in df.columns else "time"
    df["time"] = pd.to_datetime(df[ts_col], unit="ms", utc=True)
    df["symbol"] = symbol

    for c in ("sumOpenInterest", "sumOpenInterestValue",
              "openInterest", "openInterestValue"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    keep_cols = ["symbol", "time"]
    keep_cols += [c for c in df.columns if c not in keep_cols + [ts_col]]
    return df[keep_cols]


# ---------- Build dataset ----------

def build_raw_dataset(
    days_back=365 * 4,
    interval="1d",
    min_history_days=365 * 4,
    max_names=100,
):
    """
    Пайплайн:
      - строим universe: top-100 mcap ∩ USDT-M PERP ∩ >= min_history_days
      - качаем дневные klines, funding за весь период, OI (последние точки)
    """
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days_back)
    start_ts = int(start.timestamp() * 1000)
    end_ts = int(end.timestamp() * 1000)

    universe = build_perp_universe_top_mcap(
        max_names=max_names,
        min_history_days=min_history_days,
        days_back=days_back,
    )

    all_k, all_f, all_oi = [], [], []

    for i, sym in enumerate(universe, 1):
        print(f"[{i}/{len(universe)}] {sym}: klines {interval} ...")
        try:
            rows = fetch_klines_raw(sym, interval, start_ts, end_ts, limit=1500)
            kdf = klines_to_df(rows, sym)
            if not kdf.empty:
                all_k.append(kdf)
        except Exception as e:
            print(f"[ERR] {sym} klines failed: {e}")

        print(f"[{i}/{len(universe)}] {sym}: funding ...")
        try:
            fdf = fetch_funding(sym, start_ts, end_ts)
            if not fdf.empty:
                all_f.append(fdf)
        except Exception as e:
            print(f"[ERR] {sym} funding failed: {e}")

        print(f"[{i}/{len(universe)}] {sym}: OI ...")
        try:
            oidf = fetch_open_interest_hist(sym, period="4h", limit=500)
            if not oidf.empty:
                all_oi.append(oidf)
        except Exception as e:
            print(f"[ERR] {sym} oi failed: {e}")

    prices = pd.concat(all_k, ignore_index=True) if all_k else pd.DataFrame()
    funding = pd.concat(all_f, ignore_index=True) if all_f else pd.DataFrame()
    oi = pd.concat(all_oi, ignore_index=True) if all_oi else pd.DataFrame()

    print(f"[INFO] prices rows: {len(prices)} (symbols: {prices['symbol'].nunique() if not prices.empty else 0})")
    print(f"[INFO] funding rows: {len(funding)}")
    print(f"[INFO] oi rows: {len(oi)}")

    return prices, funding, oi


if __name__ == "__main__":
    # под твой запрос
    MIN_HISTORY_DAYS = 365 * 4

    prices, funding, oi = build_raw_dataset(
        days_back=365 * 4,
        interval="1d",
        min_history_days=MIN_HISTORY_DAYS,
        max_names=100,
    )

    prices.to_parquet("binance_futures_prices.parquet", index=False)
    funding.to_parquet("binance_futures_funding.parquet", index=False)
    oi.to_parquet("binance_futures_oi.parquet", index=False)

    print("[OK] Saved raw datasets.")
