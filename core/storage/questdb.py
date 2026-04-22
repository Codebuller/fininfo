"""
QuestDB storage service for time-series market data.
"""
import logging
from datetime import datetime
from typing import List, Optional, Union, Dict, Any
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from ..models import TickData, OHLCVData, OrderBookData, MarketData

logger = logging.getLogger(__name__)

class QuestDBService:
    """Service for interacting with QuestDB."""
    
    def __init__(self, host: str = "localhost", port: int = 8812, username: str = "admin", 
                 password: str = "quest", database: str = "qdb"):
        """
        Initialize QuestDB connection.
        
        Args:
            host: QuestDB host
            port: QuestDB PostgreSQL port (default: 8812)
            username: QuestDB username
            password: QuestDB password
            database: Database name (default: qdb)
        """
        self.connection_string = f"postgresql://{username}:{password}@{host}:{port}/{database}"
        self.engine = None
        self._connect()
        self._initialize_tables()
    
    def _connect(self) -> None:
        """Establish connection to QuestDB."""
        try:
            self.engine = create_engine(self.connection_string)
            # Test connection
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("Successfully connected to QuestDB")
        except SQLAlchemyError as e:
            logger.error(f"Failed to connect to QuestDB: {e}")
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
            with self.engine.connect() as conn:
                for statement in create_tables.split(';'):
                    if statement.strip():
                        conn.execute(text(statement))
                conn.commit()
            logger.info("Initialized database tables")
        except SQLAlchemyError as e:
            logger.error(f"Failed to initialize tables: {e}")
            raise
    
    def save_tick(self, tick: TickData) -> None:
        """Save tick data to QuestDB."""
        query = """
        INSERT INTO ticks (
            timestamp, exchange, symbol, bid_price, ask_price, 
            bid_size, ask_size, last_price, volume
        ) VALUES (
            :timestamp, :exchange, :symbol, :bid_price, :ask_price,
            :bid_size, :ask_size, :last_price, :volume
        )
        """
        
        params = {
            'timestamp': tick.timestamp,
            'exchange': tick.exchange.value,
            'symbol': tick.symbol.value,
            'bid_price': tick.bid_price,
            'ask_price': tick.ask_price,
            'bid_size': tick.bid_size,
            'ask_size': tick.ask_size,
            'last_price': tick.last_price,
            'volume': tick.volume
        }
        
        self._execute_query(query, params)
    
    def save_ohlcv(self, ohlcv: OHLCVData) -> None:
        """Save OHLCV data to QuestDB."""
        query = """
        INSERT INTO ohlcv (
            timestamp, exchange, symbol, timeframe, open, 
            high, low, close, volume, trades
        ) VALUES (
            :timestamp, :exchange, :symbol, :timeframe, :open,
            :high, :low, :close, :volume, :trades
        )
        """
        
        params = {
            'timestamp': ohlcv.timestamp,
            'exchange': ohlcv.exchange.value,
            'symbol': ohlcv.symbol.value,
            'timeframe': ohlcv.timeframe.value,
            'open': ohlcv.open,
            'high': ohlcv.high,
            'low': ohlcv.low,
            'close': ohlcv.close,
            'volume': ohlcv.volume,
            'trades': ohlcv.trades
        }
        
        self._execute_query(query, params)
    
    def save_orderbook_snapshot(self, orderbook: OrderBookData) -> None:
        """Save orderbook snapshot to QuestDB."""
        # Delete existing snapshot for this timestamp to avoid duplicates
        delete_query = """
        DELETE FROM orderbook_snapshots 
        WHERE timestamp = :timestamp 
        AND exchange = :exchange 
        AND symbol = :symbol
        """
        
        delete_params = {
            'timestamp': orderbook.timestamp,
            'exchange': orderbook.exchange.value,
            'symbol': orderbook.symbol.value
        }
        
        self._execute_query(delete_query, delete_params)
        
        # Insert bids
        if orderbook.bids:
            bids_query = """
            INSERT INTO orderbook_snapshots (
                timestamp, exchange, symbol, side, price, size
            ) VALUES (
                :timestamp, :exchange, :symbol, 'bid', :price, :size
            )
            """
            for level in orderbook.bids:
                params = {
                    'timestamp': orderbook.timestamp,
                    'exchange': orderbook.exchange.value,
                    'symbol': orderbook.symbol.value,
                    'price': level.price,
                    'size': level.size
                }
                self._execute_query(bids_query, params)
        
        # Insert asks
        if orderbook.asks:
            asks_query = """
            INSERT INTO orderbook_snapshots (
                timestamp, exchange, symbol, side, price, size
            ) VALUES (
                :timestamp, :exchange, :symbol, 'ask', :price, :size
            )
            """
            for level in orderbook.asks:
                params = {
                    'timestamp': orderbook.timestamp,
                    'exchange': orderbook.exchange.value,
                    'symbol': orderbook.symbol.value,
                    'price': level.price,
                    'size': level.size
                }
                self._execute_query(asks_query, params)
    
    def _execute_query(self, query: str, params: Dict[str, Any]) -> None:
        """Execute a parameterized query."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text(query), params)
                conn.commit()
        except SQLAlchemyError as e:
            logger.error(f"Query failed: {e}\nQuery: {query}\nParams: {params}")
            raise
    
    def query_to_dataframe(self, query: str, params: Optional[Dict] = None) -> pd.DataFrame:
        """
        Execute a query and return results as a pandas DataFrame.
        
        Args:
            query: SQL query string
            params: Optional parameters for the query
            
        Returns:
            DataFrame containing query results
        """
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(query), params or {})
                return pd.DataFrame(result.fetchall(), columns=result.keys())
        except SQLAlchemyError as e:
            logger.error(f"Query failed: {e}\nQuery: {query}")
            raise
    
    def get_historical_ticks(
        self, 
        symbol: str,
        start_time: datetime,
        end_time: Optional[datetime] = None,
        exchange: Optional[str] = None,
        limit: Optional[int] = 1000
    ) -> pd.DataFrame:
        """
        Retrieve historical tick data.
        
        Args:
            symbol: Trading symbol
            start_time: Start time for the query
            end_time: End time for the query (default: now)
            exchange: Exchange name (optional)
            limit: Maximum number of rows to return
            
        Returns:
            DataFrame with historical tick data
        """
        query = """
        SELECT * FROM ticks
        WHERE symbol = :symbol
        AND timestamp >= :start_time
        """
        
        params = {
            'symbol': symbol,
            'start_time': start_time
        }
        
        if end_time:
            query += " AND timestamp <= :end_time"
            params['end_time'] = end_time
            
        if exchange:
            query += " AND exchange = :exchange"
            params['exchange'] = exchange
            
        query += f" ORDER BY timestamp DESC LIMIT {limit}"
        
        return self.query_to_dataframe(query, params)
    
    def get_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start_time: datetime,
        end_time: Optional[datetime] = None,
        exchange: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Retrieve OHLCV data.
        
        Args:
            symbol: Trading symbol
            timeframe: Timeframe (e.g., '1m', '1h', '1d')
            start_time: Start time for the query
            end_time: End time for the query (default: now)
            exchange: Exchange name (optional)
            
        Returns:
            DataFrame with OHLCV data
        """
        query = """
        SELECT * FROM ohlcv
        WHERE symbol = :symbol
        AND timeframe = :timeframe
        AND timestamp >= :start_time
        """
        
        params = {
            'symbol': symbol,
            'timeframe': timeframe,
            'start_time': start_time
        }
        
        if end_time:
            query += " AND timestamp <= :end_time"
            params['end_time'] = end_time
            
        if exchange:
            query += " AND exchange = :exchange"
            params['exchange'] = exchange
            
        query += " ORDER BY timestamp"
        
        return self.query_to_dataframe(query, params)
