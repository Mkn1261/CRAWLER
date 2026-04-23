"""
crawler/state.py — Persistent crawl state with priority queue and deduplication
"""

import asyncio
import heapq
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger("bis_crawler.state")

STATE_FILE = "state/crawler_state.json"
VISITED_FILE = "state/visited_urls.json"
FAILED_FILE = "state/failed_urls.json"
CONTENT_HASHES_FILE = "state/content_hashes.json"


class CrawlerState:
    """
    Thread-safe crawler state:
    - Priority queue for pending URLs
    - Set of visited URLs
    - Set of content hashes (deduplication)
    - Failed URL log with reasons
    """

    def __init__(self, config):
        self.config = config
        self._lock = asyncio.Lock()

        # Priority queue: (priority, depth, url)
        self._queue: List[Tuple[int, int, str]] = []
        self._queued_urls: Set[str] = set()

        self.visited: Set[str] = set()
        self.failed: Dict[str, str] = {}
        self.content_hashes: Set[str] = set()

    async def enqueue(self, url: str, depth: int, priority: int = 5):
        """Add URL to priority queue if not already queued or visited."""
        async with self._lock:
            if url in self._queued_urls or url in self.visited:
                return
            if self.config.should_skip(url):
                return
            self._queued_urls.add(url)
            heapq.heappush(self._queue, (priority, depth, url))

    async def dequeue_batch(self, size: int) -> List[Tuple[str, int, int]]:
        """Pop up to `size` URLs from the priority queue."""
        async with self._lock:
            batch = []
            while self._queue and len(batch) < size:
                priority, depth, url = heapq.heappop(self._queue)
                if url not in self.visited:
                    batch.append((url, depth, priority))
            return batch

    async def is_visited(self, url: str) -> bool:
        async with self._lock:
            return url in self.visited

    async def mark_visited(self, url: str):
        async with self._lock:
            self.visited.add(url)

    async def mark_failed(self, url: str, reason: str):
        async with self._lock:
            self.failed[url] = reason

    async def is_duplicate_content(self, content_hash: str) -> bool:
        async with self._lock:
            return content_hash in self.content_hashes

    async def register_content_hash(self, content_hash: str):
        async with self._lock:
            self.content_hashes.add(content_hash)

    def queue_size(self) -> int:
        return len(self._queue)

    def visited_count(self) -> int:
        return len(self.visited)

    def save(self):
        """Persist state to disk for resume."""
        try:
            Path("state").mkdir(exist_ok=True)

            state = {
                "queue": self._queue,
                "queued_urls": list(self._queued_urls),
            }
            Path(STATE_FILE).write_text(json.dumps(state, indent=2))
            Path(VISITED_FILE).write_text(
                json.dumps(list(self.visited), indent=2)
            )
            Path(FAILED_FILE).write_text(
                json.dumps(self.failed, indent=2)
            )
            Path(CONTENT_HASHES_FILE).write_text(
                json.dumps(list(self.content_hashes), indent=2)
            )
            logger.info(
                f"State saved: {len(self.visited)} visited, "
                f"{len(self._queue)} queued, {len(self.failed)} failed"
            )
        except Exception as e:
            logger.error(f"Failed to save state: {e}")

    def load(self):
        """Load persisted state for resume."""
        try:
            if Path(STATE_FILE).exists():
                data = json.loads(Path(STATE_FILE).read_text())
                self._queue = [tuple(item) for item in data.get("queue", [])]
                heapq.heapify(self._queue)
                self._queued_urls = set(data.get("queued_urls", []))

            if Path(VISITED_FILE).exists():
                self.visited = set(json.loads(Path(VISITED_FILE).read_text()))

            if Path(FAILED_FILE).exists():
                self.failed = json.loads(Path(FAILED_FILE).read_text())

            if Path(CONTENT_HASHES_FILE).exists():
                self.content_hashes = set(json.loads(Path(CONTENT_HASHES_FILE).read_text()))

            logger.info(
                f"State loaded: {len(self.visited)} visited, "
                f"{len(self._queue)} queued"
            )
        except Exception as e:
            logger.error(f"Failed to load state: {e}")
