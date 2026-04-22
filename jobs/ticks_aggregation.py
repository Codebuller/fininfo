import asyncio
import logging
from prefect import flow, task
import pandas as pd
from datetime import datetime, timedelta
from questdb.ingress import Sender
import asyncpg
from datetime import timezone

logger = logging.getLogger(__name__)


def _normalize_timestamp_column(df: pd.DataFrame, column: str) -> pd.DataFrame:
    if column not in df.columns:
        return df

    series = df[column]
    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce")
        non_null = values.dropna()
        max_abs = non_null.abs().max() if not non_null.empty else 0
        if max_abs > 1e17:
            unit = "ns"
        elif max_abs > 1e14:
            unit = "us"
        elif max_abs > 1e11:
            unit = "ms"
        else:
            unit = "s"
        normalized = pd.to_datetime(values, unit=unit, utc=True, errors="coerce")
    else:
        normalized = pd.to_datetime(series, utc=True, errors="coerce")

    df = df.copy()
    df[column] = normalized.dt.tz_convert(None).values.astype("datetime64[ns]")
    return df


async def _load_ticks_safe(symbol: str, market_type: str, start: datetime, end: datetime) -> pd.DataFrame:
    try:
        return await load_ticks(symbol=symbol, market_type=market_type, start=start, end=end)
    except asyncpg.PostgresError as exc:
        logger.warning(
            "QuestDB query failed for %s/%s: %s",
            symbol,
            market_type,
            exc,
        )
        return pd.DataFrame()

@task
async def load_ticks(symbol: str, market_type: str, start: datetime, end: datetime) -> pd.DataFrame:
    conn = await asyncpg.connect(
        host='questdb',
        port=8812,
        user='admin',
        password='quest',
        database='qdb'
    )
    query = f"""
        SELECT * FROM ticks
        WHERE symbol = '{symbol}'
          AND market_type = '{market_type}'
          AND timestamp BETWEEN '{start}' AND '{end}';
    """
    try:
        df = await conn.fetch(query)
        return pd.DataFrame([dict(record) for record in df])
    finally:
        await conn.close()

@task
def aggregate_to_candles(df: pd.DataFrame, interval: str = '1s') -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    if 'timestamp' not in df.columns:
        return pd.DataFrame()

    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df.set_index('timestamp', inplace=True)
    candles = df.resample(interval).agg({
        'last_price': ['first', 'max', 'min', 'last'],
        'volume': 'sum'
    })
    candles.columns = ['open', 'high', 'low', 'close', 'volume']
    candles.reset_index(inplace=True)
    candles['symbol'] = df['symbol'].iloc[0]
    candles['market_type'] = df['market_type'].iloc[0]
    return candles

@task
def save_candles_to_questdb(candles: pd.DataFrame):
    if candles.empty:
        return
    candles = _normalize_timestamp_column(candles, "timestamp")
    conf= f"tcp::addr=questdb:9009;auto_flush_rows=100"
    with Sender.from_conf(conf) as sender:
        sender.dataframe(
            table_name=f"ticks_dataset",
            df=candles,
            at='timestamp'
        )
        sender.flush()

@flow
async def aggregate_flow(
    symbol: str = "BTCUSDT",
    start: datetime = datetime.now(timezone.utc) - timedelta(days=1000),
    end: datetime = datetime.now(timezone.utc),
    interval: str = "1s"
):
    df_spot = await _load_ticks_safe(symbol=symbol, market_type="spot", start=start, end=end)
    df_future = await _load_ticks_safe(symbol=symbol, market_type="future", start=start, end=end)

    if df_spot.empty and df_future.empty:
        logger.warning("No ticks found for %s, skipping aggregation", symbol)
        return f"No ticks available for {symbol}"

    candles_spot = aggregate_to_candles(df_spot, interval)
    candles_future = aggregate_to_candles(df_future, interval)
    save_candles_to_questdb(candles_spot)
    save_candles_to_questdb(candles_future)
    return f"Aggregated {symbol} ticks into {interval} candles"

if __name__ == "__main__":
    asyncio.run(aggregate_flow())
