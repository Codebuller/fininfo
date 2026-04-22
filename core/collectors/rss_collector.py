"""
RSS News Collector for Financial Data
-------------------------------------
Collects news from various financial RSS feeds including crypto, global economy,
sectors, and specific protocols.
"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Set

import aiohttp
import feedparser
from dateutil import parser

from ..models import RawArticle
from ..services.message_bus import MessageBus

logger = logging.getLogger(__name__)


class RSSCollector:
    """Collects and processes financial news from RSS feeds."""

    def __init__(
        self,
        message_bus: MessageBus,
        feed_urls: Dict[str, str],
        update_interval: int = 300,
        max_retries: int = 3,
        request_timeout: int = 30,
    ):
        """
        Args:
            message_bus: MessageBus instance for publishing news.
            feed_urls: Mapping of feed names to RSS feed URLs.
            update_interval: Time between feed updates in seconds.
            max_retries: Maximum number of retries for failed requests.
            request_timeout: Timeout for HTTP requests in seconds.
        """
        self.message_bus = message_bus
        self.feed_urls = feed_urls
        self.update_interval = update_interval
        self.max_retries = max_retries
        self.request_timeout = request_timeout

        self.seen_articles: Set[str] = set()

        self._session: Optional[aiohttp.ClientSession] = None
        self._running = False
        self._task: Optional[asyncio.Task] = None

    async def start(self) -> None:
        """Start the RSS collector loop."""
        if self._running:
            logger.warning("RSS Collector already running")
            return
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
        self._session = aiohttp.ClientSession(headers=headers)
        self._running = True
        self._task = asyncio.create_task(self._run())
        logger.info("RSS Collector started")

    async def stop(self) -> None:
        """Stop the RSS collector loop and close resources."""
        if not self._running:
            return

        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

        if self._session and not self._session.closed:
            await self._session.close()

        logger.info("RSS Collector stopped")

    async def _run(self) -> None:
        """Main loop that periodically fetches feeds."""
        while self._running:
            try:
                await self._update_feeds()
            except Exception as e:
                logger.error("Error in RSS collector main loop: %s", e, exc_info=True)

            try:
                await asyncio.sleep(self.update_interval)
            except asyncio.CancelledError:
                break

    async def _update_feeds(self) -> None:
        """Fetch and process all configured RSS feeds."""
        if not self.feed_urls:
            logger.warning("No RSS feeds configured")
            return

        tasks = [
            self._process_feed(name, url) for name, url in self.feed_urls.items()
        ]
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _process_feed(self, feed_name: str, feed_url: str) -> None:
        """Process a single RSS feed."""
        logger.debug("Fetching feed: %s", feed_name)

        content = await self._fetch_feed(feed_url)
        if not content:
            return

        parsed = feedparser.parse(content)
        entries = getattr(parsed, "entries", [])
        for entry in entries:
            try:
                await self._process_entry(entry, feed_name)
            except Exception as e:
                logger.error("Error processing entry in %s: %s", feed_name, e, exc_info=True)

    async def _fetch_feed(self, url: str) -> Optional[str]:
        """Fetch the content of an RSS feed with retries."""
        if not self._session:
            self._session = aiohttp.ClientSession()

        for attempt in range(1, self.max_retries + 1):
            try:
                async with self._session.get(url, timeout=self.request_timeout) as resp:
                    if resp.status == 200:
                        return await resp.text()
                    logger.debug("Failed to fetch %s: HTTP %s", url, resp.status)
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                logger.debug("Error fetching %s (attempt %d/%d): %s",
                               url, attempt, self.max_retries, e)

            if attempt < self.max_retries:
                await asyncio.sleep(2 ** (attempt - 1))  # Exponential backoff

        return None

    async def _process_entry(self, entry: Dict[str, Any], feed_name: str) -> None:
        article_id = entry.get("id") or entry.get("link")
        if not article_id or article_id in self.seen_articles:
            return

        published = self._parse_date(entry.get("published"))

        article = RawArticle(
            source=feed_name,
            headline=entry.get("title", "No Title"),
            content=(entry.get("content", [{}])[0].get("value")
                     if isinstance(entry.get("content"), list)
                     else entry.get("description", "")),
            author=entry.get("author"),
            link=entry.get("link"),
            at=published or datetime.now(timezone.utc),
        )

        self.message_bus.publish("news", article)

        self.seen_articles.add(article_id)
        logger.debug("Published article from %s: %s", feed_name, article.headline)

    @staticmethod
    def _parse_date(date_str: Optional[str]) -> Optional[datetime]:
        """Convert date string to timezone-aware datetime."""
        if not date_str:
            return None

        try:
            dt = parser.parse(date_str)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except (ValueError, TypeError) as e:
            logger.warning("Failed to parse date '%s': %s", date_str, e)
            return None