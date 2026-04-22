"""
Message bus client for Redpanda (Kafka-compatible).
Handles publishing and subscribing to market data events.
"""
import json
from typing import Any, Callable, Dict, Type, TypeVar, Optional
from confluent_kafka import Producer, Consumer, KafkaError
from pydantic import BaseModel
import logging
from ..models import MarketData, RawArticle
from config.settings import settings

logger = logging.getLogger(__name__)

T = TypeVar('T', bound=MarketData)

class MessageBus:
    def __init__(self, bootstrap_servers: str = settings.KAFKA_BOOTSTRAP_SERVERS):
        """
        Initialize the message bus client.
        
        Args:
            bootstrap_servers: Comma-separated list of broker addresses
        """
        self.bootstrap_servers = bootstrap_servers
        self.producer_config = {
            'bootstrap.servers': bootstrap_servers,
            'message.max.bytes': 2_000_000,  
            'queue.buffering.max.messages': 500_000,    
            'queue.buffering.max.kbytes': 50_000_000,   
            'queue.buffering.max.ms': 200,              
            'batch.num.messages': 1000,                 
            'compression.type': 'lz4',
            'acks': 'all',
        }
        self.consumer_config = {
            'bootstrap.servers': bootstrap_servers,
            'group.id': 'fininfo-consumer-group',
            'auto.offset.reset': 'earliest',
            'enable.auto.commit': False,
        }
        self.producer = Producer(self.producer_config, logger=logger)
        
    def publish(self, topic: str, message: MarketData) -> None:
        """
        Publish a message to the specified topic.
        
        Args:
            topic: Topic to publish to
            message: MarketData message to publish
        """
        
        def delivery_report(err, msg):
            if err is not None:
                logger.error(f"Message delivery failed: {err}")
            
        try:
            message_dict = message.model_dump()
            
            for key, value in message_dict.items():
                if hasattr(value, 'isoformat'):
                    message_dict[key] = value.isoformat()
            
            message_dict['__model__'] = message.__class__.__name__
            
            key = None
            if isinstance(message, RawArticle):
                key = message.source.encode('utf-8')
            elif isinstance(message, MarketData):
                key = message.symbol.encode('utf-8')
            # Publish to Kafka
            self.producer.produce(
                topic=topic,
                value=json.dumps(message_dict, default=str).encode('utf-8'),
                key=key,
                callback=delivery_report
            )
            self.producer.poll(0)
        except Exception as e:
            logger.error(f"Failed to publish message to {topic}: {e}")
            raise
            
    def subscribe(
        self,
        topics: list[str],
        message_type: Type[T],
        callback: Callable[[T], None],
        group_id: Optional[str] = None
    ) -> None:
        """
        Subscribe to one or more topics and process messages with the given callback.
        
        Args:
            topics: List of topics to subscribe to
            message_type: Expected message type (MarketData subclass)
            callback: Function to call for each message
            group_id: Consumer group ID (defaults to class default if None)
        """
        config = self.consumer_config.copy()
        if group_id:
            config['group.id'] = group_id
            
        consumer = Consumer(config)
        consumer.subscribe(topics)
        
        logger.info(f"Subscribed to topics: {', '.join(topics)}")
        
        try:
            while True:
                msg = consumer.poll(1.0)
                
                if msg is None:
                    continue
                    
                if msg.error():
                    if msg.error().code() == KafkaError._PARTITION_EOF:
                        continue
                    logger.error(f"Consumer error: {msg.error()}")
                    continue
                    
                try:
                    # Parse message
                    message_dict = json.loads(msg.value())
                    model_name = message_dict.pop('__model__', None)
                    
                    # Convert to appropriate model
                    message = message_type(**message_dict)
                    
                    # Call the callback with the deserialized message
                    callback(message)
                    
                    # Commit offset
                    consumer.commit(asynchronous=False)
                    
                except json.JSONDecodeError as e:
                    logger.error(f"Failed to decode message: {e}")
                except Exception as e:
                    logger.error(f"Error processing message: {e}")
                    
        except KeyboardInterrupt:
            logger.info("Consumer stopped by user")
        finally:
            consumer.close()
