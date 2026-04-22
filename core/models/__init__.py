"""Core data models for the FinInfo platform."""
from datetime import datetime
from typing import Dict, List, Optional, Union
from enum import Enum
from pydantic import BaseModel, Field

class Exchange(str, Enum):
    BYBIT = "bybit"
    BINANCE = "binance"
    # Add other exchanges as needed

class Symbol(str, Enum):
    BTCUSDT = "BTCUSDT"
    ETHUSDT = "ETHUSDT"
    # Add other symbols as needed

class MarketType(str, Enum):
    SPOT = "spot"
    FUTURE = "future"

class TimeFrame(str, Enum):
    TICK = "tick"
    SECOND_1 = "1s"
    MINUTE_1 = "1m"
    MINUTE_5 = "5m"
    HOUR_1 = "1h"
    DAY_1 = "1d"

class MarketData(BaseModel):
    """Base class for all market data events."""
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    exchange: Exchange
    symbol: str  # Changed from Symbol to str to support any trading pair
    market_type: str  # 'spot', 'linear' (for USDT-margined futures), or 'inverse' (for coin-margined futures)
    
class TickData(MarketData):
    """Tick-by-tick market data."""
    bid_price: float
    ask_price: float
    bid_size: float
    ask_size: float
    last_price: float
    volume: float
    
    class Config:
        schema_extra = {
            "example": {
                "timestamp": "2023-01-01T00:00:00.000Z",
                "exchange": "bybit",
                "symbol": "BTCUSDT",
                "market_type": "spot",
                "bid_price": 50000.0,
                "ask_price": 50001.0,
                "bid_size": 0.1,
                "ask_size": 0.2,
                "last_price": 50000.5,
                "volume": 1000.0
            }
        }
    
class OHLCVData(MarketData):
    """OHLCV (Open-High-Low-Close-Volume) bar data."""
    timeframe: TimeFrame
    open: float
    high: float
    low: float
    close: float
    volume: float
    trades: int = 0
    
class OrderBookLevel(BaseModel):
    """Single price level in the order book."""
    price: float
    size: float
    
class OrderBookData(MarketData):
    """Order book snapshot."""
    bids: List[OrderBookLevel] = Field(default_factory=list)
    asks: List[OrderBookLevel] = Field(default_factory=list)
    
    class Config:
        schema_extra = {
            "example": {
                "timestamp": "2023-01-01T00:00:00.000Z",
                "exchange": "bybit",
                "symbol": "BTCUSDT",
                "market_type": "linear",
                "bids": [{"price": 50000.0, "size": 0.5}, {"price": 49999.0, "size": 0.3}],
                "asks": [{"price": 50001.0, "size": 0.2}, {"price": 50002.0, "size": 0.4}]
            }
        }
    
class RawArticle(BaseModel):
    """Raw article data."""
    source: str
    headline: str
    content: Optional[str] = None
    author: Optional[str] = None
    link: Optional[str] = None
    at: datetime = Field(default_factory=datetime.utcnow)
