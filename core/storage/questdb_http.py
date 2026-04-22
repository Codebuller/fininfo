"""
QuestDB HTTP API service for time-series market data.
"""
import logging
from datetime import datetime
from typing import List, Optional, Union, Dict, Any
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from ..models import TickData, OHLCVData, OrderBookData, MarketData

logger = logging.getLogger(__name__)

class QuestDBService:
    """Service for interacting with QuestDB using HTTP API."""
    
    def __init__(self, host: str = "localhost", http_port: int = 9000, ilp_port: int = 9009,
                 username: str = "admin", password: str = "quest"):
        """
        Initialize QuestDB connection.
        
        Args:
            host: QuestDB host
            http_port: QuestDB HTTP API port (default: 9000)
            ilp_port: QuestDB InfluxDB Line Protocol port (default: 9009)
            username: QuestDB username (not used in HTTP API, kept for compatibility)
            password: QuestDB password (not used in HTTP API, kept for compatibility)
        """
        self.base_url = f"http://{host}:{http_port}"
        self.ilp_endpoint = f"http://{host}:{ilp_port}"
        
        # Configure session with retries
        self.session = self._create_session()
        
        # Test connection
        self._check_connection()
        
    def _create_session(self):
        """Create a requests session with retry logic."""
        session = requests.Session()
        retries = Retry(total=5, backoff_factor=0.5, status_forcelist=[500, 502, 503, 504])
        session.mount('http://', HTTPAdapter(max_retries=retries))
        return session
    
    def _check_connection(self) -> None:
        """Check if QuestDB is accessible."""
        try:
            response = self.session.get(f"{self.base_url}/ping")
            response.raise_for_status()
            logger.info("Successfully connected to QuestDB")
        except Exception as e:
            logger.error(f"Failed to connect to QuestDB: {e}")
            raise
    
    def _execute_sql(self, query: str) -> dict:
        """Execute a SQL query using QuestDB's HTTP API."""
        try:
            response = self.session.get(
                f"{self.base_url}/exec",
                params={"query": query}
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Error executing query: {query}. Error: {e}")
            raise
    
    def _ingest_ilp(self, table: str, records: List[dict]) -> None:
        """
        Ingest data using InfluxDB Line Protocol.
        
        Args:
            table: Target table name
            records: List of records to insert, where each record is a dict with column names as keys
        """
        if not records:
            return
            
        # Convert records to ILP format
        ilp_lines = []
        for record in records:
            # Convert timestamp to nanoseconds if it's a datetime
            if 'timestamp' in record and isinstance(record['timestamp'], datetime):
                record['timestamp'] = int(record['timestamp'].timestamp() * 1_000_000_000)
            
            # Convert all values to strings and escape special characters
            tags = []
            fields = []
            
            for k, v in record.items():
                if v is None:
                    continue
                    
                if isinstance(v, str):
                    # Escape special characters in string values
                    v = v.replace('"', '\\"').replace(' ', '\\ ').replace(',', '\\,')
                    if k in ['exchange', 'symbol', 'timeframe', 'side']:
                        tags.append(f'{k}={v}')
                    else:
                        fields.append(f'{k}="{v}"')
                elif isinstance(v, bool):
                    fields.append(f'{k}={str(v).lower()}')
                else:
                    fields.append(f'{k}={v}')
            
            ilp_line = f"{table},{','.join(tags)} {','.join(fields)}"
            ilp_lines.append(ilp_line)
        
        # Send data in batches
        batch_size = 1000
        for i in range(0, len(ilp_lines), batch_size):
            batch = '\n'.join(ilp_lines[i:i+batch_size])
            try:
                response = self.session.post(
                    self.ilp_endpoint,
                    data=batch,
                    headers={'Content-Type': 'text/plain'}
                )
                response.raise_for_status()
            except Exception as e:
                logger.error(f"Error ingesting data: {e}")
                raise
    
    def _initialize_tables(self) -> None:
        """Initialize required tables if they don't exist."""
        create_tables = """
        CREATE TABLE IF NOT EXISTS ticks (
            timestamp TIMESTAMP,
            exchange SYMBOL,
            symbol SYMBOL,
            bid_price DOUBLE,
            ask_price DOUBLE,
            bid_size DOUBLE,
            ask_size DOUBLE,
            last_price DOUBLE,
            volume DOUBLE
        ) TIMESTAMP(timestamp) PARTITION BY DAY;
        
        CREATE TABLE IF NOT EXISTS ohlcv (
            timestamp TIMESTAMP,
            exchange SYMBOL,
            symbol SYMBOL,
            timeframe SYMBOL,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE,
            volume DOUBLE,
            trades INT
        ) TIMESTAMP(timestamp) PARTITION BY DAY;
        
        CREATE TABLE IF NOT EXISTS orderbook_snapshots (
            timestamp TIMESTAMP,
            exchange SYMBOL,
            symbol SYMBOL,
            side SYMBOL,
            price DOUBLE,
            size DOUBLE
        ) TIMESTAMP(timestamp) PARTITION BY DAY;
        """
        
        try:
            for statement in create_tables.split(';'):
                if statement.strip():
                    self._execute_sql(statement.strip())
            logger.info("Initialized database tables")
        except Exception as e:
            logger.error(f"Failed to initialize tables: {e}")
            raise
    
    def save_tick(self, tick: TickData) -> None:
        """Save tick data to QuestDB."""
        record = {
            'timestamp': tick.timestamp,
            'exchange': tick.exchange,
            'symbol': tick.symbol,
            'bid_price': tick.bid_price,
            'ask_price': tick.ask_price,
            'bid_size': tick.bid_size,
            'ask_size': tick.ask_size,
            'last_price': tick.last_price,
            'volume': tick.volume
        }
        self._ingest_ilp('ticks', [record])
    
    def save_ohlcv(self, ohlcv: OHLCVData) -> None:
        """Save OHLCV data to QuestDB."""
        record = {
            'timestamp': ohlcv.timestamp,
            'exchange': ohlcv.exchange,
            'symbol': ohlcv.symbol,
            'timeframe': ohlcv.timeframe,
            'open': ohlcv.open_price,
            'high': ohlcv.high_price,
            'low': ohlcv.low_price,
            'close': ohlcv.close_price,
            'volume': ohlcv.volume,
            'trades': ohlcv.trades
        }
        self._ingest_ilp('ohlcv', [record])
    
    def save_orderbook_snapshot(self, orderbook: OrderBookData) -> None:
        """Save orderbook snapshot to QuestDB."""
        records = []
        
        # Add bids
        for price, size in orderbook.bids.items():
            records.append({
                'timestamp': orderbook.timestamp,
                'exchange': orderbook.exchange,
                'symbol': orderbook.symbol,
                'side': 'bid',
                'price': price,
                'size': size
            })
        
        # Add asks
        for price, size in orderbook.asks.items():
            records.append({
                'timestamp': orderbook.timestamp,
                'exchange': orderbook.exchange,
                'symbol': orderbook.symbol,
                'side': 'ask',
                'price': price,
                'size': size
            })
        
        self._ingest_ilp('orderbook_snapshots', records)
    
    def query(self, query: str) -> pd.DataFrame:
        """
        Execute a query and return results as a pandas DataFrame.
        
        Args:
            query: SQL query to execute
            
        Returns:
            DataFrame containing query results
        """
        try:
            result = self._execute_sql(query)
            if 'dataset' in result:
                columns = [col['name'] for col in result['columns']]
                data = result['dataset']
                return pd.DataFrame(data, columns=columns)
            return pd.DataFrame()
        except Exception as e:
            logger.error(f"Error executing query: {e}")
            raise
    
    def close(self) -> None:
        """Close the database connection."""
        self.session.close()
        logger.info("Closed QuestDB connection")
