"""
crawler/config.py — Configuration for the BIS crawler
"""

from dataclasses import dataclass, field
from typing import List, Set
import re


@dataclass
class CrawlerConfig:
    start_url: str = "https://www.bis.gov.in/?lang=en"
    base_domain: str = "bis.gov.in"
    max_depth: int = 10
    max_workers: int = 8
    chunk_size: int = 750          # tokens per RAG chunk
    chunk_overlap: int = 100       # token overlap between chunks
    output_dir: str = "output"
    enable_ocr: bool = True
    dry_run: bool = False
    resume: bool = False

    # Request settings
    request_delay: float = 0.5     # seconds between requests per worker
    request_timeout: int = 30      # seconds
    max_retries: int = 3
    retry_delay: float = 2.0

    # File size limits
    max_pdf_size_mb: int = 100
    max_doc_size_mb: int = 50

    # Priority URL patterns (crawled first)
    priority_patterns: List[str] = field(default_factory=lambda: [
        r"/the-bureau/",
        r"/product-certification/",
        r"/hallmarking",
        r"/standards/",
        r"/whats-new/",
        r"/know-your-standard/",
        r"/product-specific-information/",
        r"/rti/",
        r"/act-rules-regulations/",
        r"/scheme-",
        r"/online-information/",
        r"/catalogue-of-standards/",
    ])

    # Document file extensions to download
    document_extensions: Set[str] = field(default_factory=lambda: {
        ".pdf", ".doc", ".docx", ".xls", ".xlsx",
        ".csv", ".ppt", ".pptx", ".txt", ".rtf"
    })

    # Patterns to skip (external, social, irrelevant)
    skip_patterns: List[str] = field(default_factory=lambda: [
        r"facebook\.com",
        r"twitter\.com",
        r"youtube\.com",
        r"linkedin\.com",
        r"instagram\.com",
        r"javascript:",
        r"mailto:",
        r"tel:",
        r"#$",
        r"\?print=",
        r"wp-login",
        r"wp-admin",
        r"/feed/",
        r"\.jpg$", r"\.jpeg$", r"\.png$", r"\.gif$",
        r"\.svg$", r"\.ico$", r"\.mp4$", r"\.mp3$",
        r"\.zip$", r"\.tar\.gz$",
    ])

    # Known important seed paths to ensure coverage
    seed_paths: List[str] = field(default_factory=lambda: [
        "/?lang=en",
        "/the-bureau/?lang=en",
        "/product-certification/?lang=en",
        "/hallmarking-home/?lang=en",
        "/standards/?lang=en",
        "/whats-new/?lang=en",
        "/know-your-standard/?lang=en",
        "/rti/?lang=en",
        "/act-rules-regulations/?lang=en",
        "/online-information/?lang=en",
        "/catalogue-of-standards/?lang=en",
        "/laboratories/?lang=en",
        "/scheme-i/?lang=en",
        "/scheme-ii/?lang=en",
        "/scheme-iii/?lang=en",
        "/scheme-iv/?lang=en",
        "/scheme-v/?lang=en",
        "/scheme-vi/?lang=en",
        "/scheme-vii/?lang=en",
        "/scheme-viii/?lang=en",
        "/scheme-ix/?lang=en",
        "/scheme-x/?lang=en",
        "/scheme-xi/?lang=en",
        "/compulsory-registration-scheme/?lang=en",
        "/foreign-manufacturers-certification/?lang=en",
        "/management-system-certification/?lang=en",
        "/eco-mark-scheme/?lang=en",
        "/hallmarking-scheme/?lang=en",
    ])

    # Headers for requests
    headers: dict = field(default_factory=lambda: {
        "User-Agent": (
            "Mozilla/5.0 (compatible; BIS-RAG-Crawler/1.0; "
            "+https://github.com/your-org/bis-crawler)"
        ),
        "Accept": "text/html,application/pdf,application/xhtml+xml,*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
    })

    def is_internal_url(self, url: str) -> bool:
        """Check if URL belongs to BIS domain."""
        return self.base_domain in url

    def should_skip(self, url: str) -> bool:
        """Check if URL matches skip patterns."""
        for pattern in self.skip_patterns:
            if re.search(pattern, url, re.IGNORECASE):
                return True
        return False

    def is_document_url(self, url: str) -> bool:
        """Check if URL points to a downloadable document."""
        lower = url.lower().split("?")[0]
        return any(lower.endswith(ext) for ext in self.document_extensions)

    def get_priority(self, url: str) -> int:
        """Return crawl priority (lower = higher priority)."""
        for i, pattern in enumerate(self.priority_patterns):
            if re.search(pattern, url, re.IGNORECASE):
                return i
        return len(self.priority_patterns)
