"""
crawler/storage.py — File storage and output index management
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

logger = logging.getLogger("bis_crawler.storage")


class StorageManager:
    """
    Manages on-disk storage of:
    - Raw HTML files
    - PDF files
    - Office documents
    - Parsed page data (JSON)
    - RAG chunks (JSONL)
    - Metadata index
    - Summary report
    """

    def __init__(self, config):
        self.config = config
        self.base = Path(config.output_dir)

        # Directory layout
        self.html_dir = self.base / "documents" / "html"
        self.pdf_dir = self.base / "documents" / "pdf"
        self.doc_dir = self.base / "documents" / "other"
        self.tables_dir = self.base / "documents" / "tables"
        self.data_dir = self.base / "parsed"
        self.chunks_dir = self.base / "chunks"

        for d in [self.html_dir, self.pdf_dir, self.doc_dir,
                  self.tables_dir, self.data_dir, self.chunks_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # In-memory index for final metadata.json
        self._metadata_index: List[Dict] = []
        self._all_chunks: List[Dict] = []

    # ─── File Saving ────────────────────────────────────────────────────────────

    def save_html(self, uid: str, url: str, content: bytes) -> Path:
        path = self.html_dir / f"{uid}.html"
        path.write_bytes(content)
        return path

    def save_pdf(self, uid: str, url: str, content: bytes) -> Path:
        path = self.pdf_dir / f"{uid}.pdf"
        path.write_bytes(content)
        return path

    def save_document(self, uid: str, url: str, content: bytes) -> Path:
        # Try to infer extension from URL
        ext = Path(url.split("?")[0]).suffix or ".bin"
        path = self.doc_dir / f"{uid}{ext}"
        path.write_bytes(content)
        return path

    def save_page_data(self, uid: str, data: Dict):
        """Save parsed page/document data as JSON."""
        path = self.data_dir / f"{uid}.json"

        # Build metadata index entry
        meta_entry = {
            "id": uid,
            "title": data.get("title", ""),
            "url": data.get("url", ""),
            "content_type": data.get("content_type", ""),
            "department": data.get("department", ""),
            "pub_date": data.get("pub_date") or data.get("creation_date", ""),
            "page_count": data.get("page_count", 0),
            "table_count": len(data.get("tables", [])),
            "section_count": len(data.get("sections", [])),
            "char_count": len(data.get("full_text", "")),
            "is_scanned": data.get("is_scanned", False),
            "crawled_at": datetime.utcnow().isoformat(),
        }
        self._metadata_index.append(meta_entry)

        # Save tables separately for easy querying
        for i, table in enumerate(data.get("tables", [])):
            self._save_table(uid, i, table)

        # Save full parsed data
        save_data = {k: v for k, v in data.items() if k != "full_text"}
        save_data["text_preview"] = data.get("full_text", "")[:500]
        try:
            path.write_text(json.dumps(save_data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            logger.error(f"Failed to save page data {uid}: {e}")

    def _save_table(self, uid: str, table_index: int, table: Dict):
        """Save individual table as JSON."""
        path = self.tables_dir / f"{uid}_t{table_index}.json"
        try:
            path.write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            logger.error(f"Failed to save table {uid}_{table_index}: {e}")

    def save_chunks(self, uid: str, chunks: List[Dict]):
        """Append chunks to per-document JSONL file and in-memory list."""
        if not chunks:
            return

        path = self.chunks_dir / f"{uid}.jsonl"
        try:
            with open(path, "w", encoding="utf-8") as f:
                for chunk in chunks:
                    f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.error(f"Failed to save chunks {uid}: {e}")

        self._all_chunks.extend(chunks)

    # ─── Index Files ─────────────────────────────────────────────────────────────

    def write_metadata_index(self):
        """Write the master metadata index."""
        path = self.base / "metadata.json"
        try:
            path.write_text(
                json.dumps(self._metadata_index, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info(f"Metadata index written: {len(self._metadata_index)} documents → {path}")
        except Exception as e:
            logger.error(f"Failed to write metadata index: {e}")

    def write_chunks_index(self):
        """Write all chunks to a single JSONL file for vector ingestion."""
        path = self.base / "vector_chunks.jsonl"
        try:
            with open(path, "w", encoding="utf-8") as f:
                for chunk in self._all_chunks:
                    f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            logger.info(f"Chunks index written: {len(self._all_chunks)} chunks → {path}")
        except Exception as e:
            logger.error(f"Failed to write chunks index: {e}")

        # Also write a human-readable JSON sample (first 100 chunks)
        sample_path = self.base / "vector_chunks_sample.json"
        sample_path.write_text(
            json.dumps(self._all_chunks[:100], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def write_summary(self, stats: Dict):
        """Write a final summary report."""
        summary = {
            "crawl_completed_at": datetime.utcnow().isoformat(),
            "statistics": stats,
            "total_documents_indexed": len(self._metadata_index),
            "total_chunks": len(self._all_chunks),
            "output_structure": {
                "metadata_index": "output/metadata.json",
                "vector_chunks_jsonl": "output/vector_chunks.jsonl",
                "raw_html": "output/documents/html/",
                "raw_pdfs": "output/documents/pdf/",
                "raw_docs": "output/documents/other/",
                "tables": "output/documents/tables/",
                "parsed_data": "output/parsed/",
                "per_doc_chunks": "output/chunks/",
            },
        }

        path = self.base / "crawl_summary.json"
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"Summary written → {path}")

        # Human-readable report
        report_lines = [
            "BIS Knowledge Base Crawl Report",
            "=" * 50,
            f"Completed at: {summary['crawl_completed_at']}",
            "",
            "Statistics:",
        ]
        for k, v in stats.items():
            report_lines.append(f"  {k:<30}: {v}")
        report_lines += [
            "",
            f"Documents indexed : {len(self._metadata_index)}",
            f"Chunks generated  : {len(self._all_chunks)}",
            "",
            "Output files:",
            "  output/metadata.json         → Master document index",
            "  output/vector_chunks.jsonl   → All RAG chunks (vector DB ready)",
            "  output/documents/pdf/        → All downloaded PDFs",
            "  output/documents/tables/     → Extracted tables as JSON",
            "  output/parsed/               → Full parsed document data",
        ]

        report_path = self.base / "crawl_report.txt"
        report_path.write_text("\n".join(report_lines), encoding="utf-8")
