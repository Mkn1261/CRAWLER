"""
crawler/engine.py — Async crawl engine orchestrating the full BIS pipeline
"""

import asyncio
import hashlib
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Set, Optional
from urllib.parse import urljoin, urlparse, urlencode, parse_qs, urlunparse

import aiohttp
from aiohttp import ClientSession, ClientTimeout

from .config import CrawlerConfig
from .parsers.html_parser import HTMLParser
from .parsers.pdf_parser import PDFParser
from .parsers.doc_parser import DocParser
from .chunker import RAGChunker
from .storage import StorageManager
from .state import CrawlerState

logger = logging.getLogger("bis_crawler.engine")


class BISCrawlerEngine:
    """
    Main orchestrator for the BIS website crawler.
    Uses asyncio + aiohttp for concurrent HTTP requests.
    Maintains a priority queue: important BIS sections crawled first.
    """

    def __init__(self, config: CrawlerConfig):
        self.config = config
        self.state = CrawlerState(config)
        self.storage = StorageManager(config)
        self.chunker = RAGChunker(config)
        self.html_parser = HTMLParser(config)
        self.pdf_parser = PDFParser(config)
        self.doc_parser = DocParser(config)

        # Runtime tracking
        self._stats = defaultdict(int)
        self._lock = asyncio.Lock()
        self._semaphore = None   # initialized in run()

    async def run(self) -> Dict:
        """Main entry point. Runs the full crawl pipeline."""
        if self.config.resume:
            self.state.load()
            logger.info(f"Resuming: {len(self.state.visited)} already visited URLs")
        else:
            # Seed with known important paths
            for path in self.config.seed_paths:
                url = f"https://www.bis.gov.in{path}"
                await self.state.enqueue(url, depth=0, priority=0)

        self._semaphore = asyncio.Semaphore(self.config.max_workers)

        timeout = ClientTimeout(total=self.config.request_timeout)
        connector = aiohttp.TCPConnector(limit=self.config.max_workers * 2, ssl=False)

        async with ClientSession(
            headers=self.config.headers,
            timeout=timeout,
            connector=connector,
        ) as session:
            await self._crawl_loop(session)

        # Final output assembly
        self.storage.write_metadata_index()
        self.storage.write_chunks_index()
        self.storage.write_summary(dict(self._stats))

        return dict(self._stats)

    async def _crawl_loop(self, session: ClientSession):
        """Pull URLs from the priority queue and dispatch workers."""
        while True:
            batch = await self.state.dequeue_batch(size=self.config.max_workers)
            if not batch:
                # Queue empty — check if any workers still running
                if self._stats["active_workers"] == 0:
                    break
                await asyncio.sleep(0.5)
                continue

            tasks = [
                asyncio.create_task(self._process_url(session, url, depth, priority))
                for url, depth, priority in batch
            ]
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _process_url(self, session: ClientSession, url: str, depth: int, priority: int):
        """Process a single URL: fetch, parse, extract links, chunk."""
        async with self._semaphore:
            async with self._lock:
                self._stats["active_workers"] += 1

            try:
                if await self.state.is_visited(url):
                    return

                await self.state.mark_visited(url)
                await asyncio.sleep(self.config.request_delay)

                logger.info(f"[depth={depth}] {url}")

                content, content_type, final_url = await self._fetch(session, url)
                if content is None:
                    return

                url = final_url  # handle redirects
                url_hash = hashlib.sha256(url.encode()).hexdigest()[:12]

                # Route to appropriate parser
                if self._is_pdf(url, content_type):
                    await self._handle_pdf(url, content, url_hash)
                elif self._is_office_doc(url, content_type):
                    await self._handle_office_doc(url, content, url_hash, content_type)
                else:
                    # HTML page
                    links, page_data = await self._handle_html(url, content, url_hash)

                    if depth < self.config.max_depth:
                        for link, link_priority in links:
                            normalized = self._normalize_url(link, url)
                            if normalized and self._should_crawl(normalized):
                                await self.state.enqueue(
                                    normalized,
                                    depth=depth + 1,
                                    priority=min(priority, link_priority),
                                )

            except asyncio.TimeoutError:
                logger.warning(f"Timeout: {url}")
                await self.state.mark_failed(url, "timeout")
                self._stats["failed_urls"] += 1
            except Exception as e:
                logger.error(f"Error processing {url}: {e}")
                await self.state.mark_failed(url, str(e))
                self._stats["failed_urls"] += 1
            finally:
                async with self._lock:
                    self._stats["active_workers"] -= 1

    async def _fetch(self, session: ClientSession, url: str, retry: int = 0):
        """Fetch a URL with retry logic. Returns (content_bytes, content_type, final_url)."""
        try:
            async with session.get(url, allow_redirects=True) as resp:
                if resp.status == 200:
                    content = await resp.read()
                    content_type = resp.headers.get("Content-Type", "")
                    final_url = str(resp.url)
                    self._stats["bytes_downloaded"] += len(content)
                    return content, content_type, final_url

                elif resp.status in (301, 302, 303, 307, 308):
                    location = resp.headers.get("Location", "")
                    if location:
                        return await self._fetch(session, urljoin(url, location), retry)

                elif resp.status == 429:
                    wait = float(resp.headers.get("Retry-After", "5"))
                    logger.warning(f"Rate limited. Waiting {wait}s for {url}")
                    await asyncio.sleep(wait)
                    if retry < self.config.max_retries:
                        return await self._fetch(session, url, retry + 1)

                else:
                    logger.warning(f"HTTP {resp.status}: {url}")
                    return None, None, url

        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            if retry < self.config.max_retries:
                wait = self.config.retry_delay * (2 ** retry)
                logger.warning(f"Retry {retry+1}/{self.config.max_retries} for {url}: {e}")
                await asyncio.sleep(wait)
                return await self._fetch(session, url, retry + 1)
            logger.error(f"Failed after {self.config.max_retries} retries: {url}")
            return None, None, url

        return None, None, url

    async def _handle_html(self, url: str, content: bytes, url_hash: str):
        """Parse HTML page, extract content and links."""
        page_data = self.html_parser.parse(url, content)

        if not self.config.dry_run:
            # Save raw HTML
            html_path = self.storage.save_html(url_hash, url, content)

            # Save extracted text and tables
            self.storage.save_page_data(url_hash, page_data)

            # Generate RAG chunks
            chunks = self.chunker.chunk_page(page_data)
            self.storage.save_chunks(url_hash, chunks)

            self._stats["pages_crawled"] += 1
            self._stats["chunks_generated"] += len(chunks)
            self._stats["tables_extracted"] += len(page_data.get("tables", []))

        # Collect links with priorities
        links_with_priority = []
        for link in page_data.get("links", []):
            priority = self.config.get_priority(link)
            links_with_priority.append((link, priority))

        return links_with_priority, page_data

    async def _handle_pdf(self, url: str, content: bytes, url_hash: str):
        """Download and parse a PDF document."""
        size_mb = len(content) / (1024 * 1024)
        if size_mb > self.config.max_pdf_size_mb:
            logger.warning(f"PDF too large ({size_mb:.1f}MB), skipping: {url}")
            return

        # Check duplicate by content hash
        content_hash = hashlib.sha256(content).hexdigest()
        if await self.state.is_duplicate_content(content_hash):
            logger.debug(f"Duplicate PDF content, skipping: {url}")
            return
        await self.state.register_content_hash(content_hash)

        if self.config.dry_run:
            self._stats["documents_downloaded"] += 1
            return

        # Save PDF file
        pdf_path = self.storage.save_pdf(url_hash, url, content)

        # Parse PDF
        try:
            pdf_data = self.pdf_parser.parse(str(pdf_path), url)
            self.storage.save_page_data(url_hash, pdf_data)

            chunks = self.chunker.chunk_document(pdf_data)
            self.storage.save_chunks(url_hash, chunks)

            self._stats["documents_downloaded"] += 1
            self._stats["pdfs_parsed"] += 1
            self._stats["chunks_generated"] += len(chunks)
            self._stats["tables_extracted"] += len(pdf_data.get("tables", []))

            logger.info(f"PDF parsed: {pdf_data.get('title', 'untitled')} "
                       f"({pdf_data.get('page_count', 0)} pages, {len(chunks)} chunks)")

        except Exception as e:
            logger.error(f"PDF parse error for {url}: {e}")
            self._stats["failed_urls"] += 1

    async def _handle_office_doc(self, url: str, content: bytes, url_hash: str, content_type: str):
        """Handle Word/Excel/PPT documents."""
        size_mb = len(content) / (1024 * 1024)
        if size_mb > self.config.max_doc_size_mb:
            logger.warning(f"Document too large ({size_mb:.1f}MB), skipping: {url}")
            return

        content_hash = hashlib.sha256(content).hexdigest()
        if await self.state.is_duplicate_content(content_hash):
            return
        await self.state.register_content_hash(content_hash)

        if self.config.dry_run:
            self._stats["documents_downloaded"] += 1
            return

        doc_path = self.storage.save_document(url_hash, url, content)

        try:
            doc_data = self.doc_parser.parse(str(doc_path), url, content_type)
            self.storage.save_page_data(url_hash, doc_data)

            chunks = self.chunker.chunk_document(doc_data)
            self.storage.save_chunks(url_hash, chunks)

            self._stats["documents_downloaded"] += 1
            self._stats["chunks_generated"] += len(chunks)

        except Exception as e:
            logger.error(f"Doc parse error for {url}: {e}")

    def _normalize_url(self, url: str, base: str) -> Optional[str]:
        """Normalize and resolve a URL relative to base."""
        try:
            if not url or url.startswith("#"):
                return None
            full = urljoin(base, url)
            parsed = urlparse(full)

            # Remove fragment
            normalized = urlunparse((
                parsed.scheme, parsed.netloc,
                parsed.path, parsed.params,
                parsed.query, ""
            ))

            # Ensure lang=en parameter is present for BIS pages
            if self.config.base_domain in normalized and "lang=" not in normalized:
                sep = "&" if "?" in normalized else "?"
                normalized += f"{sep}lang=en"

            return normalized
        except Exception:
            return None

    def _should_crawl(self, url: str) -> bool:
        """Decide whether to crawl a URL."""
        if not url:
            return False
        if not self.config.is_internal_url(url):
            return False
        if self.config.should_skip(url):
            return False
        return True

    def _is_pdf(self, url: str, content_type: str) -> bool:
        return (
            url.lower().split("?")[0].endswith(".pdf") or
            "application/pdf" in (content_type or "")
        )

    def _is_office_doc(self, url: str, content_type: str) -> bool:
        url_lower = url.lower().split("?")[0]
        office_extensions = {".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".csv", ".rtf"}
        office_types = {
            "application/msword",
            "application/vnd.openxmlformats-officedocument",
            "application/vnd.ms-excel",
            "application/vnd.ms-powerpoint",
            "text/csv",
        }
        has_ext = any(url_lower.endswith(ext) for ext in office_extensions)
        has_type = any(t in (content_type or "") for t in office_types)
        return has_ext or has_type

    def save_state(self):
        """Persist state for resume capability."""
        self.state.save()
        logger.info("State saved.")
