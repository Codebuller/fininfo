"""
Bybit market data collector.
Collects real-time market data from Bybit (spot and futures) and publishes it to the message bus.
"""
import asyncio
import logging
from typing import Dict, List, Optional, Set, Union
import time
from pybit.unified_trading import WebSocket
from ..models import TickData, OrderBookData, Exchange, Symbol, MarketType
from ..services.message_bus import MessageBus
from config.settings import settings
from functools import partial

logger = logging.getLogger(__name__)

class BybitCollector:
    """Collects market data from Bybit and publishes to message bus."""
    
    def __init__(
            self,
            message_bus: MessageBus,
            testnet: bool = False,
            market_types: Optional[List[str]] = None,
            symbols: Optional[List[str]] = None
        ):
        """
        Initialize the Bybit collector.
        
        Args:
            message_bus: MessageBus instance for publishing data
            testnet: Whether to use Bybit testnet
            market_types: List of market types to collect ('spot', 'linear', 'inverse')
            symbols: List of symbols to collect data for (None for all available)
        """
        self.message_bus = message_bus
        self.testnet = testnet
        self.ws_clients: Dict[MarketType, WebSocket] = {}
        self.symbols = symbols or settings.TOP_SYMBOLS
        # Convert string market types to MarketType enum values
        self.market_types: List[MarketType] = []
        for mt in settings.MARKET_TYPES:
            if mt.lower() == 'spot':
                self.market_types.append(MarketType.SPOT)
            elif mt.lower() in ['linear', 'inverse', 'futures']:
                self.market_types.append(MarketType.FUTURE)     
        self.running = False
        self._tasks: List[asyncio.Task] = []
        
    def _get_topic_name(self, market_type: MarketType, data_type: str) -> str:
        """Get the topic name for a given market type and data type.
        
        Args:
            market_type: The market type (SPOT or FUTURE)
            data_type: The type of data (ticker, orderbook, etc.)
            
        Returns:
            str: The formatted topic name for Bybit's WebSocket
        """
        # Use 'linear' as the default for futures (both linear and inverse)
        market_str = 'spot' if market_type == MarketType.SPOT else 'linear'
        return f"{market_str}.public.{data_type}"
    
    async def _on_tick(self, message: dict, market_type: MarketType) -> None:
        """Handle incoming tick data."""
        try:
            data = message.get('data', {})
            if not data or not isinstance(data, dict):
                return
                
            symbol = data.get('s', '').upper()
            if not symbol or (self.symbols and symbol not in self.symbols):
                return
                
            tick = TickData(
                exchange=Exchange.BYBIT,
                symbol=symbol,
                market_type=market_type.name.lower(),
                bid_price=float(data.get('bp', 0)),
                ask_price=float(data.get('ap', 0)),
                bid_size=float(data.get('b', 0)),
                ask_size=float(data.get('a', 0)),
                last_price=float(data.get('lp', 0)),
                volume=float(data.get('v', 0)),
                timestamp=data.get('ts', None)
            )
            
            # Publish to message bus
            topic = self._get_topic_name(market_type, 'ticks')
            self.message_bus.publish(topic, tick)
            
            # Log periodically to avoid flooding logs
            if tick.symbol in ['BTCUSDT', 'ETHUSDT'] and tick.timestamp % 60 == 0:
                logger.debug(f"Tick - {tick.symbol} {market_type.name}: {tick.last_price}")
            
        except Exception as e:
            logger.error(f"Error processing {market_type.name} tick data: {e}", exc_info=True)
    
    def _on_orderbook(self, message: dict, market_type: MarketType) -> None:
        """Handle incoming orderbook data."""
        try:
            # Extract data from message
            data = message  # Handle both direct and nested data
            symbol = data.get('s', '').upper()
            
            if not symbol or (self.symbols and symbol not in self.symbols):
                return
                
            # Initialize orderbook levels
            bids = []
            asks = []
            
            # Process bids if they exist
            if 'b' in data and isinstance(data['b'], list):
                for level in data['b']:
                    if isinstance(level, (list, tuple)) and len(level) >= 2:
                        try:
                            price = float(level[0])
                            size = float(level[1])
                            bids.append({'price': price, 'size': size})
                        except (ValueError, TypeError) as e:
                            logger.warning(f"Invalid bid level {level} for {symbol}: {e}")
            
            # Process asks if they exist
            if 'a' in data and isinstance(data['a'], list):
                for level in data['a']:
                    if isinstance(level, (list, tuple)) and len(level) >= 2:
                        try:
                            price = float(level[0])
                            size = float(level[1])
                            asks.append({'price': price, 'size': size})
                        except (ValueError, TypeError) as e:
                            logger.warning(f"Invalid ask level {level} for {symbol}: {e}")
            
            # Sort bids (descending) and asks (ascending)
            bids.sort(key=lambda x: -x['price'])
            asks.sort(key=lambda x: x['price'])
            
            # Get timestamp, default to current time if not provided
            timestamp = data.get('ts')
            if timestamp is None:
                timestamp = int(time.time() * 1000)  # Current time in milliseconds
            
            try:
                orderbook = OrderBookData(
                    exchange=Exchange.BYBIT,
                    symbol=symbol,
                    market_type=market_type.name.lower(),
                    bids=bids,
                    asks=asks,
                    timestamp=timestamp
                )
                
                # Publish the orderbook to the message bus - pass the Pydantic model directly
                topic = self._get_topic_name(market_type, 'orderbook')
                self.message_bus.publish(topic, orderbook)
                
                # Log periodically to avoid flooding logs
                if symbol in ['BTCUSDT', 'ETHUSDT'] and timestamp % 60000 == 0:  # Log every minute
                    logger.debug(f"Orderbook - {symbol} {market_type.name}: "
                               f"{len(bids)} bids, {len(asks)} asks")
                
            except Exception as e:
                logger.error(f"Error creating OrderBookData for {symbol}: {e}", exc_info=True)
            
            # Publish to message bus
            topic = self._get_topic_name(market_type, 'orderbook')
            self.message_bus.publish(topic, orderbook)
            
        except Exception as e:
            logger.error(f"Error processing {market_type.name} orderbook: {e}", exc_info=True)

    def _process_ticker(self, data: dict, market_type: MarketType, timestamp: int) -> None:
        """Process ticker data from WebSocket."""
        try:
            # Extract symbol from data or topic
            symbol = data.get('symbol', '').upper()

            last_price = float(data.get('lastPrice') or data.get('data', {}).get('lastPrice', 0))
            volume = float(data.get('volume24h') or data.get('data', {}).get('volume24h', 0))
            tick_data = TickData(
                type='ticker',
                exchange=Exchange.BYBIT,
                symbol=symbol,
                last_price=last_price,
                volume=volume,
                timestamp=timestamp,
                bid_price=float(data.get('bid1Price') or data.get('data', {}).get('bid1Price', 0)),
                ask_price=float(data.get('ask1Price') or data.get('data', {}).get('ask1Price', 0)),
                bid_size=float(data.get('bid1Size') or data.get('data', {}).get('bid1Size', 0)),
                ask_size=float(data.get('ask1Size') or data.get('data', {}).get('ask1Size', 0)),
                market_type=market_type
            )
            
            # Publish to message bus - pass the Pydantic model directly
            topic = self._get_topic_name(market_type, 'ticker')
            self.message_bus.publish(topic, tick_data)
            
        except Exception as e:
            logger.error(f"Error processing ticker data: {e}", exc_info=True)
    
    def _handle_message(self, message: dict, market_type: MarketType) -> None:
        """Handle incoming WebSocket messages."""
        try: 
            if 'topic' in message:
                # V5 WebSocket format
                topic = message['topic']
                timestamp = int(float(message.get('ts', 0)))
                data = message.get('data', {})
                
                # Route to appropriate handler based on topic
                if 'ticker' in topic:
                    if isinstance(data, list):
                        for ticker in data:
                            self._process_ticker(ticker, market_type, timestamp)
                    elif isinstance(data, dict):
                        self._process_ticker(data, market_type, timestamp)
                    else:
                        logger.warning(f"Unexpected ticker data format: {data}")
                elif 'orderbook' in topic:
                    self._on_orderbook(data, market_type)
                else:
                    logger.debug(f"Unhandled topic: {topic}")
            
            # Handle connection-related messages
            elif 'op' in message:
                if message.get('op') == 'subscribe' and message.get('success'):
                    logger.debug(f"Successfully subscribed to: {message.get('args', [])}")
                elif message.get('ret_msg') == 'pong':
                    pass  # Ignore pong messages
                else:
                    logger.debug(f"Received operation message: {message}")
            else:
                logger.debug(f"Unhandled message format: {message}")
                
        except Exception as e:
            logger.error(f"Error handling WebSocket message: {e}", exc_info=True)
    
    def _initialize_websocket(self, market_type: MarketType) -> WebSocket:
        """Initialize WebSocket client for a specific market type."""
        # Map our MarketType to Bybit's expected values
        channel_type = 'linear'  # Default to linear for futures
        if market_type == MarketType.SPOT:
            channel_type = 'spot'
            
        ws = WebSocket(
            testnet=self.testnet,
            channel_type=channel_type,
            ping_timeout=20,
            ping_interval=30,
        )
        
        self.ws_clients[market_type] = ws
        return ws
    
    async def _subscribe_to_market(self, market_type: MarketType) -> None:
        """Subscribe to data feeds for a specific market type."""
        ws = self._initialize_websocket(market_type)
        handler_with_context = partial(self._handle_message, market_type=market_type)
        try:
            for symbol in self.symbols:
                ws.ticker_stream(
                    symbol=symbol,
                    callback=handler_with_context,
                )
            
            for symbol in self.symbols:
                ws.orderbook_stream(
                    symbol=symbol,
                    depth=200,
                    callback=handler_with_context
                )
            
            # Small delay to avoid rate limiting
            await asyncio.sleep(0.1)
            logger.info(f"Subscribed to {len(self.symbols)} {market_type.name} symbols")
            
        except Exception as e:
            logger.error(f"Error subscribing to {market_type.name} market: {e}", exc_info=True)
            raise

    async def _start_connection(self, market_type: MarketType) -> None:
        """Start a single WebSocket connection."""
        try:
            await self._subscribe_to_market(market_type)
            logger.info(f"Successfully started {market_type.name} market data collection")
        except Exception as e:
            logger.error(f"Error starting {market_type.name} market data collection: {e}")
            raise

    async def _monitor_connections(self) -> None:
        """Monitor WebSocket connections and handle reconnections."""
        # while self.running:
        #     try:
        #         for market_type, ws in list(self.ws_clients.items()):
        #             if not hasattr(ws, 'ws') or not ws.ws.connected:
        #                 logger.warning(f"WebSocket connection lost for {market_type.name}, attempting to reconnect...")
        #                 await self.stop()
        #                 await self._start_connection(market_type)
        #         await asyncio.sleep(5)
        #     except Exception as e:
        #         logger.error(f"Error in connection monitor: {e}")
        #         await asyncio.sleep(5)

    async def start(self) -> None:
        """Start the WebSocket connections and subscribe to data feeds."""
        if self.running:
            return
            
        self.running = True
        # Start a connection for each market type
        for market_type in self.market_types:
            try:
                await self._start_connection(market_type)
                logger.info(f"Started {market_type.name} market data collection")
            except Exception as e:
                logger.error(f"Error starting {market_type.name} market data collection: {e}")
        # Start monitoring connections
        self._tasks.append(asyncio.create_task(self._monitor_connections()))
        # self._ping_loop()

    async def stop(self) -> None:
        """Stop all WebSocket connections and tasks."""
        if not self.running:
            return
            
        self.running = False
        
        # Cancel all running tasks
        for task in self._tasks:
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                    
        # Close all WebSocket connections
        for ws in self.ws_clients.values():
            try:
                await ws.close()
            except Exception as e:
                logger.error(f"Error closing WebSocket: {e}")
        
            
        # Clear the clients dictionary
        self.ws_clients.clear()
        logger.info("All WebSocket connections closed")
