#!/usr/bin/env python3
"""
BIS (Bureau of Indian Standards) Complete Web Crawler & RAG Pipeline
=====================================================================
Crawls https://www.bis.gov.in, downloads all documents, extracts text,
chunks content, and builds a RAG-ready knowledge corpus.

Usage:
    python main.py [--resume] [--max-depth N] [--workers N]

Requirements:
    pip install -r requirements.txt
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from crawler.engine import BISCrawlerEngine
from crawler.config import CrawlerConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/crawler.log"),
    ],
)
logger = logging.getLogger("bis_crawler")


def parse_args():
    parser = argparse.ArgumentParser(description="BIS Knowledge Base Crawler")
    parser.add_argument("--resume", action="store_true", help="Resume from previous state")
    parser.add_argument("--max-depth", type=int, default=10, help="Max crawl depth (default: 10)")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent workers (default: 8)")
    parser.add_argument("--chunk-size", type=int, default=750, help="Token chunk size for RAG (default: 750)")
    parser.add_argument("--chunk-overlap", type=int, default=100, help="Chunk overlap tokens (default: 100)")
    parser.add_argument("--output-dir", type=str, default="output", help="Output directory")
    parser.add_argument("--no-ocr", action="store_true", help="Disable OCR for scanned PDFs")
    parser.add_argument("--dry-run", action="store_true", help="Crawl URLs only, no downloads")
    return parser.parse_args()


def main():
    args = parse_args()

    # Ensure required directories exist
    for d in ["logs", "output/documents/html", "output/documents/pdf",
              "output/documents/tables", "output/chunks", "state"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    config = CrawlerConfig(
        start_url="https://www.bis.gov.in/?lang=en",
        max_depth=args.max_depth,
        max_workers=args.workers,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        output_dir=args.output_dir,
        enable_ocr=not args.no_ocr,
        dry_run=args.dry_run,
        resume=args.resume,
    )

    logger.info("=" * 60)
    logger.info("BIS Knowledge Base Crawler Starting")
    logger.info(f"  Start URL  : {config.start_url}")
    logger.info(f"  Max Depth  : {config.max_depth}")
    logger.info(f"  Workers    : {config.max_workers}")
    logger.info(f"  Chunk Size : {config.chunk_size} tokens")
    logger.info(f"  OCR        : {'enabled' if config.enable_ocr else 'disabled'}")
    logger.info(f"  Output Dir : {config.output_dir}")
    logger.info("=" * 60)

    engine = BISCrawlerEngine(config)

    try:
        stats = asyncio.run(engine.run())
        logger.info("\n" + "=" * 60)
        logger.info("CRAWL COMPLETE — Final Statistics")
        logger.info(f"  Pages Crawled         : {stats['pages_crawled']}")
        logger.info(f"  Documents Downloaded  : {stats['documents_downloaded']}")
        logger.info(f"  PDFs Parsed           : {stats['pdfs_parsed']}")
        logger.info(f"  Tables Extracted      : {stats['tables_extracted']}")
        logger.info(f"  Chunks Generated      : {stats['chunks_generated']}")
        logger.info(f"  Failed URLs           : {stats['failed_urls']}")
        logger.info(f"  Total Size (MB)       : {stats['total_size_mb']:.1f}")
        logger.info("=" * 60)
        logger.info(f"Output written to: {config.output_dir}/")
    except KeyboardInterrupt:
        logger.info("Crawler interrupted by user. State saved for resume.")
        engine.save_state()
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        engine.save_state()
        sys.exit(1)


if __name__ == "__main__":
    main()
