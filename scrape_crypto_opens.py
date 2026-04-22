"""
Utility script for building a Binance-derived opens matrix.

The scraper grabs hundreds of the most liquid USDT pairs and stitches roughly
the last four years of 1d candles into a single CSV named crypto_opens.csv.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd
import requests

BINANCE_BASE_URL = "https://api.binance.com"
MAX_KLINE_LIMIT = 1000
DEFAULT_OUTPUT = Path("data/crypto_opens.csv")
DEFAULT_FORBIDDEN_BASES = (
    "USDT",
    "USDC",
    "USD",
    "BUSD",
    "TUSD",
    "FDUSD",
    "USDP",
    "USDS",
    "USDD",
    "USDE",
    "USDX",
    "USDK",
    "USDL",
    "USDM",
    "USDSB",
    "USDSC",
    "DAI",
    "FRAX",
    "GUSD",
    "LUSD",
    "USDJ",
    "USDN",
    "EUR",
    "GBP",
    "AUD",
    "CAD",
    "JPY",
    "CHF",
    "BRL",
    "TRY",
    "RUB",
    "NGN",
    "ZAR",
    "MXN",
)
KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]


@dataclass
class ScrapeConfig:
    top_n: int = 250
    quote_asset: str = "USDT"
    years: float = 4.0
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    output_path: Path = DEFAULT_OUTPUT
    request_pause: float = 0.2
    min_coverage: float = 0.95
    forbidden_bases: Sequence[str] = DEFAULT_FORBIDDEN_BASES


def _parse_date(date_str: Optional[str], fallback: datetime) -> datetime:
    if not date_str:
        return fallback
    parsed = pd.to_datetime(date_str, utc=True)
    if isinstance(parsed, pd.Series):
        parsed = parsed.iloc[0]
    return parsed.to_pydatetime().replace(tzinfo=timezone.utc)


def _is_valid_symbol(symbol: str, meta: Dict[str, dict], cfg: ScrapeConfig) -> bool:
    info = meta.get(symbol)
    if info is None:
        return False
    if info.get("status") != "TRADING":
        return False
    if info.get("quoteAsset") != cfg.quote_asset:
        return False
    perms = info.get("permissions", [])
    if perms and not {"SPOT", "MARGIN"}.intersection(perms):
        return False
    base = info.get("baseAsset", "").upper()
    if not base or not base.isalpha():
        return False
    for forbidden in cfg.forbidden_bases:
        if base == forbidden.upper():
            return False
    blacklist = ("UP", "DOWN", "BEAR", "BULL")
    if any(token in base for token in blacklist):
        return False
    return True


def fetch_symbol_metadata(quote_asset: str) -> Dict[str, dict]:
    """
    Return Binance exchange metadata keyed by symbol for the requested quote asset.
    """
    try:
        resp = requests.get(f"{BINANCE_BASE_URL}/api/v3/exchangeInfo", timeout=15)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError("Failed to fetch Binance exchange metadata.") from exc

    payload = resp.json()
    mapping: Dict[str, dict] = {}
    for symbol_info in payload.get("symbols", []):
        if symbol_info.get("quoteAsset") != quote_asset:
            continue
        mapping[symbol_info["symbol"]] = symbol_info
    if not mapping:
        raise RuntimeError(f"No exchange metadata found for quote asset {quote_asset}.")
    return mapping


def fetch_top_symbols(limit: int, cfg: ScrapeConfig, metadata: Dict[str, dict]) -> List[str]:
    try:
        resp = requests.get(f"{BINANCE_BASE_URL}/api/v3/ticker/24hr", timeout=15)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError("Failed to fetch Binance ticker snapshot.") from exc

    tickers = resp.json()
    filtered = [
        t
        for t in tickers
        if _is_valid_symbol(t["symbol"], metadata, cfg)
    ]
    filtered.sort(key=lambda t: float(t.get("quoteVolume", 0.0)), reverse=True)
    symbols = [t["symbol"] for t in filtered[:limit]]
    if not symbols:
        raise RuntimeError("No symbols matched the provided filters.")
    return symbols


def _fetch_symbol_opens(
    symbol: str,
    start: datetime,
    end: datetime,
    pause: float,
) -> pd.Series:
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    rows: List[List[float]] = []

    while start_ms < end_ms:
        params = {
            "symbol": symbol,
            "interval": "1d",
            "limit": MAX_KLINE_LIMIT,
            "startTime": start_ms,
            "endTime": end_ms,
        }
        try:
            resp = requests.get(f"{BINANCE_BASE_URL}/api/v3/klines", params=params, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"Failed to fetch klines for {symbol}") from exc

        batch = resp.json()
        if not batch:
            break

        rows.extend(batch)
        last_open_time = batch[-1][0]
        next_start = last_open_time + 1
        if next_start <= start_ms:
            break
        start_ms = next_start

        if len(batch) < MAX_KLINE_LIMIT:
            break
        time.sleep(pause)

    if not rows:
        raise RuntimeError(f"No data returned for {symbol}")

    frame = pd.DataFrame(rows, columns=KLINE_COLUMNS)
    frame["open_time"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True).dt.tz_localize(None)
    frame["open"] = frame["open"].astype(float)

    series = frame.set_index("open_time")["open"].sort_index()
    series.name = symbol
    mask = (series.index >= start.replace(tzinfo=None)) & (series.index <= end.replace(tzinfo=None))
    return series.loc[mask]


def scrape_crypto_opens(cfg: ScrapeConfig) -> pd.DataFrame:
    now_utc = datetime.now(timezone.utc)
    default_start = now_utc - timedelta(days=int(cfg.years * 365) + 30)
    start_dt = _parse_date(cfg.start_date, default_start)
    end_dt = _parse_date(cfg.end_date, now_utc)
    if start_dt >= end_dt:
        raise ValueError("start_date must be earlier than end_date.")

    metadata = fetch_symbol_metadata(cfg.quote_asset)
    symbols = fetch_top_symbols(cfg.top_n, cfg, metadata)

    series_map: Dict[str, pd.Series] = {}
    for symbol in symbols:
        try:
            series_map[symbol] = _fetch_symbol_opens(symbol, start_dt, end_dt, cfg.request_pause)
        except Exception as exc:
            print(f"Skipping {symbol}: {exc}")
            continue
        time.sleep(cfg.request_pause)

    if not series_map:
        raise RuntimeError("Unable to assemble any open-series data.")

    opens = pd.DataFrame(series_map).sort_index()
    opens.index.name = "date"
    opens = opens.ffill().dropna(how="all")

    if cfg.min_coverage > 0:
        coverage = opens.notna().mean()
        keep = coverage[coverage >= cfg.min_coverage].index
        dropped = coverage[coverage < cfg.min_coverage]
        if dropped.size:
            names = ", ".join(dropped.index[:10])
            suffix = "..." if dropped.size > 10 else ""
            print(
                f"Dropping {dropped.size} symbols below {cfg.min_coverage:.2%} coverage: "
                f"{names}{suffix}"
            )
        opens = opens.loc[:, keep]

    if opens.shape[1] == 0:
        raise RuntimeError("All symbols were dropped after coverage filtering.")

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    opens.to_csv(cfg.output_path)
    return opens


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Scrape Binance opens into crypto_opens.csv")
    parser.add_argument("--top-n", type=int, default=250, help="Number of symbols ranked by quote volume.")
    parser.add_argument("--quote-asset", type=str, default="USDT", help="Quote asset to target (e.g. USDT).")
    parser.add_argument("--years", type=float, default=4.0, help="Lookback horizon in years (>=1).")
    parser.add_argument("--start-date", type=str, default=None, help="Optional ISO start date override.")
    parser.add_argument("--end-date", type=str, default=None, help="Optional ISO end date override.")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT), help="Destination CSV path.")
    parser.add_argument("--pause", type=float, default=0.2, help="Sleep between paginated requests (seconds).")
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.95,
        help="Minimum non-missing ratio required per asset (0-1).",
    )
    parser.add_argument(
        "--allow-base",
        action="append",
        default=None,
        help="Base asset symbol to explicitly allow even if blocked by default filters. Can be repeated.",
    )
    parser.add_argument(
        "--block-base",
        action="append",
        default=None,
        help="Additional base asset symbol to block (case-insensitive). Can be repeated.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = ScrapeConfig(
        top_n=args.top_n,
        quote_asset=args.quote_asset,
        years=args.years,
        start_date=args.start_date,
        end_date=args.end_date,
        output_path=Path(args.output),
        request_pause=args.pause,
        min_coverage=args.min_coverage,
    )
    forbidden = set(DEFAULT_FORBIDDEN_BASES)
    if args.block_base:
        forbidden.update(x.upper() for x in args.block_base)
    if args.allow_base:
        forbidden.difference_update(x.upper() for x in args.allow_base)
    cfg.forbidden_bases = tuple(sorted(forbidden))
    opens = scrape_crypto_opens(cfg)
    print(f"Saved {opens.shape[1]} symbols across {opens.shape[0]} days to {cfg.output_path}")


if __name__ == "__main__":
    main()
