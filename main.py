"""
FinInfo - Main Application Entry Point
"""
import asyncio
import logging
import threading
import time
from typing import Any, List

from core.collectors.bybit_collector import BybitCollector
from core.collectors.rss_collector import RSSCollector
from core.services.message_bus import MessageBus
from core.storage.questdb_http import QuestDBService
from workers.db_writer import DBWorker
from config.settings import settings

# Configure logging
logging.basicConfig(
    level=settings.LOG_LEVEL,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
    ]
)
logger = logging.getLogger(__name__)

class FinInfoApp:
    """Main application class for FinInfo."""
    
    def __init__(self):
        """Initialize the application."""
        self.running = False
        self.message_bus = MessageBus(
            bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS
        )
        self.storage = self._bootstrap_questdb()
        
        # Initialize collectors
        self.collectors: List[Any] = [
            BybitCollector(
                symbols=settings.TOP_SYMBOLS,
                message_bus=self.message_bus,
                testnet=settings.BYBIT_TESTNET,
                market_types=settings.MARKET_TYPES
            ),
            RSSCollector(
                message_bus=self.message_bus,
                feed_urls=settings.RSS_FEEDS,
                update_interval=getattr(settings, 'RSS_UPDATE_INTERVAL', 10)
            )
        ]            
        
        # Initialize database writer worker
        topics = [
            "linear.public.ticker", "linear.public.orderbook",
            "spot.public.orderbook", "spot.public.ticker",
            "news"  # Add news topic for RSS collector
        ]
        self.workers = DBWorker(
            bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
            topics=topics
        )
        self.workers_thread = None
    
    def _bootstrap_questdb(self) -> QuestDBService:
        """Wait for QuestDB and create the required tables."""
        last_error: Exception | None = None
        for attempt in range(1, 31):
            try:
                logger.info("Connecting to QuestDB (attempt %s/30)...", attempt)
                return QuestDBService(
                    host=settings.QUESTDB_HOST,
                    http_port=9000,
                    ilp_port=settings.QUESTDB_PORT,
                )
            except Exception as exc:
                last_error = exc
                logger.warning("QuestDB not ready yet: %s", exc)
                time.sleep(2)

        raise RuntimeError("QuestDB did not become ready") from last_error
        
    def _start_workers(self):
        """Start the workers in a separate thread."""
        logger.info("Starting workers...")
        self.workers_thread = threading.Thread(
            target=self.workers.run,
            daemon=True
        )
        self.workers_thread.start()
    
    def _stop_workers(self):
        """Stop the workers thread."""
        if self.workers_thread and self.workers_thread.is_alive():
            logger.info("Stopping workers...")
            self.workers_thread.join(timeout=5)
    
    def _handle_shutdown(self, signum, frame):
        """Handle shutdown signals."""
        logger.info("Shutdown signal received. Stopping application...")
        self.running = False
    
    async def start(self):
        """Start the application."""
        if self.running:
            return
            
        self.running = True
        logger.info("Starting FinInfo application...")
        try:
            # Start workers
            self._start_workers()
            
            # Start collectors
            for collector in self.collectors:
                await collector.start()

            
            
            while self.running:
                await asyncio.sleep(1)
                
        except asyncio.CancelledError:
            logger.info("Application shutdown requested...")
        except Exception as e:
            logger.exception(f"Application error: {e}")
            raise
        finally:
            await self.stop()
    
    async def stop(self):
        """Stop the application."""
        if not self.running:
            return
            
        logger.info("Stopping FinInfo application...")
        self.running = False
        
        # Stop collectors
        stop_tasks = []
        for collector in self.collectors:
            try:
                stop_tasks.append(collector.stop())
            except Exception as e:
                logger.error(f"Error stopping collector: {e}")
        
        # Wait for all collectors to stop with a timeout
        if stop_tasks:
            try:
                await asyncio.wait_for(asyncio.gather(*stop_tasks), timeout=5.0)
            except asyncio.TimeoutError:
                logger.warning("Timeout while waiting for collectors to stop")

        try:
            self.storage.close()
        except Exception as e:
            logger.warning("Error closing QuestDB session: %s", e)
                
        logger.info("Application stopped")


async def run_app():
    """Run the application with proper cleanup."""
    app = FinInfoApp()
    
    try:
        await app.start()
    except KeyboardInterrupt:
        logger.info("Shutdown requested...")
    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        return 1
    finally:
        await app.stop()
    
    return 0

def main():
    """Main entry point for the application."""
    try:
        return asyncio.run(run_app())
    except KeyboardInterrupt:
        logger.info("Shutdown complete")
        return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
