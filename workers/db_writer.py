import json
import time
import threading
import logging
from typing import Dict, Any, List, Union
from datetime import datetime

import pandas as pd
from confluent_kafka import Consumer, KafkaError

from config.settings import settings
from workers.questdb_writer import QuestDBWriter

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
BATCH_SIZE = 100
BATCH_TIMEOUT = 0.1

class DBWorker:
    """Consumes Kafka messages and writes to QuestDB."""

    def __init__(self, bootstrap_servers: str, topics: List[str]):
        self.running = False
        self.topics = topics
        self.consumer = self._create_consumer(bootstrap_servers)
        self.writer = QuestDBWriter(
            conf="tcp::addr=localhost:9009;auto_flush_rows=100"
        )

    def _create_consumer(self, bootstrap_servers: str) -> Consumer:
        conf = {
            "bootstrap.servers": bootstrap_servers,
            "group.id": "db-writer-group",
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False
        }
        return Consumer(conf)

    def _validate_and_normalize_tick(self, msg: Dict[str, Any]) -> Union[Dict[str, Any], None]:
        """Validate and normalize tick data message."""
        try:
            required = ["symbol", "last_price", "timestamp"]
            if not all(k in msg for k in required):
                return None

            ts = msg["timestamp"]
            if isinstance(ts, str):
                ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            elif isinstance(ts, (int, float)):
                # numeric epoch in ms or s -> will be normalized later by writer
                pass

            return {
                "symbol": str(msg.get("symbol", "")),
                "exchange": str(msg.get("exchange", "")),
                "market_type": str(msg.get("market_type", "")),
                "timestamp": ts,
                "last_price": float(msg.get("last_price", 0)),
                "bid_price": float(msg["bid_price"]) if msg.get("bid_price") is not None else None,
                "ask_price": float(msg["ask_price"]) if msg.get("ask_price") is not None else None,
                "bid_size": float(msg["bid_size"]) if msg.get("bid_size") is not None else None,
                "ask_size": float(msg["ask_size"]) if msg.get("ask_size") is not None else None,
                "volume": float(msg["volume"]) if msg.get("volume") is not None else None,
            }
        except Exception as e:
            logger.error(f"Failed to normalize tick data: {e}", exc_info=True)
            return None

    def _validate_and_normalize_orderbook(self, msg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Validate and normalize orderbook message."""
        try:
            data = msg.get('data', msg)
            required = ["symbol", "bids", "asks"]
            if not all(k in data for k in required):
                return []

            ts = data.get("timestamp", time.time() * 1000)
            if isinstance(ts, str):
                ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            elif isinstance(ts, (int, float)):
                # keep numeric; writer will interpret as ms/s
                pass

            book_entries = []
            base_data = {
                "symbol": str(data.get("symbol", "")).upper(),
                "exchange": "bybit",
                "market_type": str(data.get("market_type", "")),
                "timestamp": ts,
            }

            bids = data.get("bids", [])
            for i, level in enumerate(bids[:10]):
                try:
                    if isinstance(level, (list, tuple)) and len(level) >= 2:
                        price, size = float(level[0]), float(level[1])
                    elif isinstance(level, dict) and "price" in level and "size" in level:
                        price, size = float(level["price"]), float(level["size"])
                    else:
                        continue

                    entry = base_data.copy()
                    entry.update({
                        "side": 1,
                        "price": price,
                        "size": size,
                        "level": i + 1
                    })
                    book_entries.append(entry)
                except (ValueError, TypeError) as e:
                    logger.warning(f"Invalid bid level {level}: {e}")

            asks = data.get("asks", [])
            for i, level in enumerate(asks[:10]):
                try:
                    if isinstance(level, (list, tuple)) and len(level) >= 2:
                        price, size = float(level[0]), float(level[1])
                    elif isinstance(level, dict) and "price" in level and "size" in level:
                        price, size = float(level["price"]), float(level["size"])
                    else:
                        continue

                    entry = base_data.copy()
                    entry.update({
                        "side": 2,
                        "price": price,
                        "size": size,
                        "level": i + 1
                    })
                    book_entries.append(entry)
                except (ValueError, TypeError) as e:
                    logger.warning(f"Invalid ask level {level}: {e}")

            return book_entries

        except Exception as e:
            logger.error(f"Failed to normalize orderbook data: {e}", exc_info=True)
            return []

    def write_tick(self, tick: Dict[str, Any], table_name: str):
        df = pd.DataFrame([tick])
        return self.writer.send_df(table_name, df, timestamp_col='timestamp')
    
    def write_orderbook(self, orderbook: Dict[str, Any], table_name: str):
        df = pd.DataFrame([orderbook])
        return self.writer.send_df(table_name, df, timestamp_col='timestamp')
        
    def write_news(self, news: Dict[str, Any], table_name: str):
        """Write news data to the specified table."""
        try:
            # Convert the news dictionary to a DataFrame
            news_df = pd.DataFrame([news])
            # Ensure the publish_date is in the correct format
            if 'at' in news_df.columns and pd.api.types.is_datetime64_any_dtype(news_df['at']):
                news_df['at'] = pd.to_datetime(news_df['at'])
            self.writer.send_df(table_name, news_df, timestamp_col='at')
        except Exception as e:
            logger.error(f"Failed to write news to database: {e}", exc_info=True)
            return False

    def _validate_and_normalize_news(self, msg: Dict[str, Any]) -> Union[Dict[str, Any], None]:
        """Validate and normalize news message."""
        try:
            required = ["headline", "source", "at", "link", "content"]
            if not all(k in msg for k in required):
                return None
            
            # Convert timestamp if it exists, otherwise use current time
            timestamp = msg.get("at")
            if timestamp:
                if isinstance(timestamp, str):
                    timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                elif isinstance(timestamp, (int, float)):
                    timestamp = datetime.fromtimestamp(timestamp / 1000 if timestamp > 1e12 else timestamp)
            else:
                timestamp = datetime.now(timezone.utc)

            return {
                "headline": str(msg.get("headline", "")),
                "source": str(msg.get("source", "")),
                "at": timestamp,
                "link": str(msg.get("link", "")),
                "content": str(msg.get("content", "")),
                "author": str(msg.get("author", "")),
            }
        except Exception as e:
            logger.error(f"Failed to normalize news data: {e}", exc_info=True)
            return None

    def _validate_and_normalize(self, msg: Union[str, bytes, Dict[str, Any]]) -> Union[Dict[str, Any], List[Dict[str, Any]], None]:
        """Route message to appropriate normalizer based on content."""
        try:
            if isinstance(msg, bytes):
                msg = msg.decode("utf-8")
            if isinstance(msg, str):
                msg = json.loads(msg)

            # Check if this is a news message
            if "source" in msg and "headline" in msg and "at" in msg:
                return self._validate_and_normalize_news(msg)
            # Check if this is an orderbook message
            elif "bids" in msg and "asks" in msg:
                return self._validate_and_normalize_orderbook(msg)
            # Otherwise treat as tick data
            else:
                return self._validate_and_normalize_tick(msg)

        except Exception as e:
            logger.error(f"Failed to process message: {e}, raw={msg}", exc_info=True)
            return None

    def run(self):
        """Start consuming and writing loop."""
        self.running = True
        self.consumer.subscribe(self.topics)
        logger.info(f"Consuming from topics: {', '.join(self.topics)}")

        try:
            while self.running:
                messages = self.consumer.consume(num_messages=100, timeout=0.2)
                if not messages:    
                    continue

                for message in messages:
                    if message.error():
                        if message.error().code() == KafkaError._PARTITION_EOF:
                            continue
                        logger.error(f"Kafka error: {message.error()}")
                        continue

                    try:
                        msg_value = message.value()
                        if msg_value is None:
                            continue

                        msg = json.loads(msg_value.decode('utf-8'))
                        normalized = self._validate_and_normalize(msg)
                        if normalized:
                            if isinstance(normalized, list):
                                for entry in normalized:
                                    self.write_orderbook(entry, table_name='orderbook')
                            # Check if this is a news message by checking for news-specific fields
                            elif all(k in normalized for k in ["headline", "source", "at"]):
                                self.write_news(normalized, table_name='news')
                            else:
                                self.write_tick(normalized, table_name='ticks')

                    except json.JSONDecodeError as e:
                        logger.error(f"Failed to decode message: {e}")
                    except Exception as e:
                        logger.error(f"Error processing message from topic {message.topic()}: {e}", exc_info=True)

                self.consumer.commit(asynchronous=False)

        except KeyboardInterrupt:
            logger.info("Shutdown requested")
        except Exception as e:
            logger.error(f"Worker error: {e}", exc_info=True)
        finally:
            self.shutdown()

    def shutdown(self):
        """Graceful shutdown."""
        logger.info("Shutting down worker...")
        self.running = False
        try:
            self.writer.close()
            self.consumer.close()
        except Exception as e:
            logger.error(f"Error during shutdown: {e}", exc_info=True)


if __name__ == "__main__":
    import signal
    import sys

    # pass topics as a list
    worker = DBWorker(
        bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
        topics=["linear.public.ticker"]
    )

    def handle_signal(sig, frame):
        logger.info("Received termination signal")
        worker.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    worker.run()
