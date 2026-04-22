"""
Application configuration settings.
"""
import os
from pathlib import Path
from pydantic import Field, PostgresDsn, validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List, Optional, Dict, Any
from core.models import Symbol, Exchange

DOTENV = os.path.join(os.path.dirname(__file__), ".env")

class Settings(BaseSettings):
    """Application settings."""

    model_config = SettingsConfigDict(env_file=DOTENV, case_sensitive=True)

    # Application
    APP_NAME: str = Field(default="fininfo", env="APP_NAME")
    DEBUG: bool = Field(default=True, env="DEBUG")
    LOG_LEVEL: str = Field(default="INFO", env="LOG_LEVEL")
    ENVIRONMENT: str = Field(default="development", env="ENVIRONMENT")
    
    # Message Bus (Redpanda/Kafka)
    KAFKA_BOOTSTRAP_SERVERS: str = Field(
        default="redpanda:9092" if os.getenv('DOCKER') == 'true' else "localhost:19092",
        env="KAFKA_BOOTSTRAP_SERVERS"
    )
    
    # QuestDB
    QUESTDB_HOST: str = Field(
        default="questdb" if os.getenv('DOCKER') == 'true' else "localhost",
        env="QUESTDB_HOST"
    )
    QUESTDB_PORT: int = Field(default=9009, env="QUESTDB_PORT")
    QUESTDB_USER: str = Field(default="admin", env="QUESTDB_USER")
    QUESTDB_PASSWORD: str = Field(default="quest", env="QUESTDB_PASSWORD")
    QUESTDB_DATABASE: str = Field(default="qdb", env="QUESTDB_DATABASE")
    
    # Bybit
    BYBIT_TESTNET: bool = Field(default=True, env="BYBIT_TESTNET")
    BYBIT_API_KEY: str = Field(default="", env="BYBIT_API_KEY")
    BYBIT_API_SECRET: str = Field(default="", env="BYBIT_API_SECRET")
    
    # Market types to collect data for (spot, linear, inverse)
    MARKET_TYPES: List[str] = Field(
        default=['spot', 'linear'],
        env='MARKET_TYPES',
        description='List of market types to collect data for (spot, linear, inverse)'
    )
    
    # RSS Feed Configuration
    RSS_FEEDS: Dict[str, str] = {
        # Global Market News
        'MarketWatch Marketpulse': 'https://feeds.content.dowjones.io/public/rss/mw_marketpulse',
        'CNBC': 'https://www.cnbc.com/id/10000664/device/rss/rss.html',
        'Bloomberg': 'https://feeds.bloomberg.com/markets/news.rss',
        'Reuters Business News': 'https://reutersbest.com/feed/',
        'Financial Times': 'https://www.ft.com/rss/home',
        'The Wall Street Journal': 'https://feeds.content.dowjones.io/public/rss/socialeconomyfeed',

        # Cryptocurrency News
        'Cointelegraph': 'https://cointelegraph.com/rss-feeds',
        'CoinDesk': 'https://www.coindesk.com/tag/rss',
        'Bitcoin News': 'https://bitcoinnews.com/rss-feed/',
        'CCN Crypto News': 'https://www.ccn.com/rss-feeds/crypto/',
        'Crypto Adventure': 'https://cryptoadventure.com/feed',
        'Blockchain.News': 'https://blockchain.news/feed',

        # Economic & Sector News
        'The Economic Times': 'https://economictimes.indiatimes.com/rssfeedstopstories.cms',
        'Economy Watch': 'https://economywatch.com/feed',
        'Financial Times Economy': 'https://www.ft.com/rss/economy',
        'Newsmax Economy': 'https://www.newsmax.com/rss/economy/2',
        'Econoday': 'https://www.econoday.com/rss/',
        'NPR Economy': 'https://www.npr.org/rss/rss.php?id=510289',
        'BBC Economy': 'https://www.bbc.co.uk/news/business/economy/rss.xml',
        'CNBC Economic News': 'https://www.cnbc.com/id/10000664/device/rss/rss.html',
        'The Economist': 'https://www.economist.com/rss',
        'Al Jazeera Economy': 'https://www.aljazeera.com/xml/rss/all.xml',
        'RTTNews Economy': 'https://www.rttnews.com/RSS/EconomicNews.xml',
        'RTTNews US Market Update': 'https://www.rttnews.com/RSS/USMarketUpdate.xml',
        'EconoTimes': 'https://www.econotimes.com/rss',
        'Yahoo Finance Economy': 'https://finance.yahoo.com/rss/economy',
        'U.S. News Economy': 'https://www.usnews.com/rss/economy',
        'International Business Times Economy': 'https://www.ibtimes.com/rss/economy',
        'The Diplomat Economy': 'https://thediplomat.com/rss/economy/',
        'Euronews Real Economy': 'https://www.euronews.com/rss?level=theme&name=economy',
        'Mint Economy': 'https://www.livemint.com/rss/economy',
        'Finance Monthly': 'https://www.finance-monthly.com/rss',
        'BBC Economy': 'https://www.bbc.co.uk/news/business/economy/rss.xml',
        'The Washington Post Economy': 'https://www.washingtonpost.com/rss/economy/',
        'Zee Business Economy': 'https://www.zeebiz.com/rss/economy',
        'Budapest Business Journal Economy': 'https://bbj.hu/feed/',
        'Investing.com Economy': 'https://www.investing.com/webmaster-tools/rss',
        'The Wall Street Journal Economy': 'https://feeds.content.dowjones.io/public/rss/socialeconomyfeed',
        'The Wire Economy': 'https://thewire.in/rss/economy',
        'The Financial Express Economy': 'https://www.financialexpress.com/rss/economy',
    }

    RSS_UPDATE_INTERVAL: int = 300  # 5 minutes

    # Top 50 trading pairs (spot and futures)
    TOP_SYMBOLS: List[str] = [
        'BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'SOLUSDT', 'XRPUSDT',
        'ADAUSDT', 'DOGEUSDT', 'AVAXUSDT', 'DOTUSDT', 'LINKUSDT',
        'MATICUSDT',  'LTCUSDT', 'BCHUSDT', 'UNIUSDT',
        'ATOMUSDT', 'ETCUSDT', 'XLMUSDT', 'ALGOUSDT',
        'FILUSDT', 'ICPUSDT', 'AAVEUSDT', 'THETAUSDT',
        'EOSUSDT', 'FTMUSDT', 'AXSUSDT',
        'EGLDUSDT', 'NEARUSDT', 'FLOWUSDT', 'SANDUSDT', 'MANAUSDT',
        'GALAUSDT', 'APEUSDT', 'DYDXUSDT', 'CRVUSDT', 'LDOUSDT',
        'QNTUSDT', 'GRTUSDT', 'RUNEUSDT', '1INCHUSDT', 'MKRUSDT',
        'COMPUSDT', 'ZECUSDT', 
    ]
    
    # Timeframes for OHLCV data
    TIMEFRAMES: List[str] = [
        "1s", "1m", "5m", "15m", "1h", "4h", "1d"
    ]
    
    # Data collection settings
    COLLECT_TICKS: bool = True
    COLLECT_ORDERBOOK: bool = True
    ORDERBOOK_DEPTH: int = 25
    
    # Prefect
    PREFECT_API_URL: str = "http://localhost:4200"
    PREFECT_FLOW_RUN_CONCURRENCY: int = 5

# Global settings instance
settings = Settings()
