import time
import logging
from questdb.ingress import Sender, TimestampNanos
from threading import Lock
from config.settings import settings
import pandas as pd

logger = logging.getLogger(__name__)

class QuestDBWriter:
    """
    Singleton QuestDB writer with automatic reconnect & retries.
    """
    _instance = None
    _lock = Lock()

    def __new__(cls, conf: str, retries: int = 3, retry_delay: float = 1.0):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
        return cls._instance

    def __init__(self, conf: str, retries: int = 3, retry_delay: float = 1.0):
        if getattr(self, "_initialized", False):
            return
        self.conf = f"tcp::addr={settings.QUESTDB_HOST}:{settings.QUESTDB_PORT};auto_flush_rows=100"
        self.retries = retries
        self.retry_delay = retry_delay
        self._connect_sender()  # create + establish
        self._initialized = True

    def _connect_sender(self):
        """(Re)connect to QuestDB Sender."""
        if hasattr(self, "sender") and self.sender:
            try:
                self.sender.close()
            except Exception:
                pass
        self.sender = Sender.from_conf(self.conf)
        self.sender.establish()
        logger.info("QuestDB Sender established")

    def _retry(self, func, *args, **kwargs):
        """Generic retry with reconnection."""
        last_exc = None
        for attempt in range(self.retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exc = e
                logger.warning(
                    f"{func.__name__} failed (attempt {attempt+1}/{self.retries}): {e}"
                )
                time.sleep(self.retry_delay)
                # try reconnecting before next attempt
                try:
                    self._connect_sender()
                except Exception as conn_e:
                    logger.error(f"Reconnect failed: {conn_e}")
        raise last_exc

    def send_row(self, table_name: str, symbols: dict, columns: dict, timestamp: TimestampNanos):
        """Send a row with retry & reconnect."""
        # self.sender.
        return self._retry(
            self._send_row, table_name, symbols, columns, timestamp
        )

    def _send_row(self, table_name, symbols, columns, timestamp):
        self.sender.row(table_name, symbols=symbols, columns=columns, at=timestamp)

    def send_df(self, table_name, df, timestamp_col):
        return self._retry(
            self._send_df, table_name, df, timestamp_col
        )

    def _normalize_timestamp_column(self, df, timestamp_col):
        """QuestDB dataframe sender needs timezone-naive nanosecond timestamps."""
        if timestamp_col not in df.columns:
            return df

        series = df[timestamp_col]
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

        normalized = normalized.dt.tz_convert(None)

        df = df.copy()
        df[timestamp_col] = pd.Series(
            normalized.values.astype("datetime64[ns]"),
            index=df.index,
        )
        return df

    def _send_df(self, table_name, df, timestamp_col):
        df = self._normalize_timestamp_column(df, timestamp_col)
        self.sender.dataframe(
            df,
            table_name=table_name,
            at=timestamp_col
        )

    def flush(self):
        """Flush with retry & reconnect."""
        return self._retry(self.sender.flush)

    def close(self):
        """Gracefully close."""
        try:
            self.sender.flush()
            self.sender.close()
        except Exception as e:
            logger.warning(f"Close failed: {e}")
