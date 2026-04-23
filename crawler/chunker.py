"""
crawler/chunker.py — Token-aware RAG chunking with rich metadata
"""

import hashlib
import logging
import re
from typing import Dict, List, Optional

logger = logging.getLogger("bis_crawler.chunker")


def _word_count(text: str) -> int:
    """Approximate token count (words ≈ 0.75 tokens; use word count as proxy)."""
    return len(text.split())


def _approx_tokens(text: str) -> int:
    """Better token approximation: ~1.3 words per token on average."""
    return max(1, int(len(text.split()) / 1.3))


class RAGChunker:
    """
    Splits parsed document content into overlapping chunks suitable for
    vector database ingestion (FAISS, Pinecone, Weaviate, etc.).

    Each chunk carries rich metadata for precise retrieval and attribution.
    """

    def __init__(self, config):
        self.chunk_size = config.chunk_size      # target tokens per chunk
        self.overlap = config.chunk_overlap       # overlap tokens
        self.config = config

    def chunk_page(self, page_data: Dict) -> List[Dict]:
        """Chunk an HTML page."""
        chunks = []
        sections = page_data.get("sections", [])

        for section in sections:
            heading = section.get("heading", "")
            text = section.get("text", "")

            if not text.strip():
                continue

            sub_chunks = self._split_text(text)
            for i, chunk_text in enumerate(sub_chunks):
                chunk = self._make_chunk(
                    text=chunk_text,
                    source_url=page_data["url"],
                    doc_title=page_data.get("title", ""),
                    section_heading=heading,
                    content_type="html",
                    chunk_index=i,
                    total_chunks=len(sub_chunks),
                    department=page_data.get("department", ""),
                    pub_date=page_data.get("pub_date", ""),
                    breadcrumb=page_data.get("breadcrumb", []),
                )
                chunks.append(chunk)

        # Also chunk tables as special entries
        for table in page_data.get("tables", []):
            table_chunks = self._chunk_table(table, page_data["url"], page_data.get("title", ""))
            chunks.extend(table_chunks)

        return chunks

    def chunk_document(self, doc_data: Dict) -> List[Dict]:
        """Chunk a parsed document (PDF, Word, Excel, etc.)."""
        chunks = []
        sections = doc_data.get("sections", [])
        content_type = doc_data.get("content_type", "document")

        # If no sections but has full_text, treat as one section
        if not sections and doc_data.get("full_text"):
            sections = [{"heading": None, "text": doc_data["full_text"]}]

        for section in sections:
            heading = section.get("heading", "")
            text = section.get("text", "")

            if not text.strip():
                continue

            # Prepend heading to first chunk for context
            context_prefix = f"{heading}\n\n" if heading else ""

            sub_chunks = self._split_text(context_prefix + text)
            for i, chunk_text in enumerate(sub_chunks):
                chunk = self._make_chunk(
                    text=chunk_text,
                    source_url=doc_data.get("url", ""),
                    doc_title=doc_data.get("title", ""),
                    section_heading=heading,
                    content_type=content_type,
                    chunk_index=i,
                    total_chunks=len(sub_chunks),
                    page_num=self._extract_page_num(chunk_text),
                    author=doc_data.get("author", ""),
                    pub_date=doc_data.get("creation_date", ""),
                    file_path=doc_data.get("file_path", ""),
                )
                chunks.append(chunk)

        # Chunk tables
        for table in doc_data.get("tables", []):
            table_chunks = self._chunk_table(
                table, doc_data.get("url", ""), doc_data.get("title", "")
            )
            chunks.extend(table_chunks)

        return chunks

    def _split_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks of ~chunk_size tokens.
        Tries to split on paragraph boundaries first, then sentence boundaries.
        """
        text = text.strip()
        if not text:
            return []

        if _approx_tokens(text) <= self.chunk_size:
            return [text]

        # Try paragraph-level split
        paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
        if len(paragraphs) > 1:
            return self._merge_splits(paragraphs)

        # Fall back to sentence-level split
        sentences = self._split_sentences(text)
        if len(sentences) > 1:
            return self._merge_splits(sentences)

        # Fall back to hard word-level split
        return self._hard_split(text)

    def _merge_splits(self, parts: List[str]) -> List[str]:
        """
        Merge parts into chunks of chunk_size with overlap.
        """
        chunks = []
        current_parts = []
        current_tokens = 0
        overlap_buffer = []

        for part in parts:
            part_tokens = _approx_tokens(part)

            if current_tokens + part_tokens > self.chunk_size and current_parts:
                # Flush current chunk
                chunks.append("\n\n".join(current_parts))
                # Create overlap: keep last N tokens worth of parts
                overlap_buffer = []
                overlap_tokens = 0
                for p in reversed(current_parts):
                    pt = _approx_tokens(p)
                    if overlap_tokens + pt <= self.overlap:
                        overlap_buffer.insert(0, p)
                        overlap_tokens += pt
                    else:
                        break
                current_parts = overlap_buffer[:]
                current_tokens = sum(_approx_tokens(p) for p in current_parts)

            current_parts.append(part)
            current_tokens += part_tokens

        if current_parts:
            chunks.append("\n\n".join(current_parts))

        return chunks

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitter
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    def _hard_split(self, text: str) -> List[str]:
        """Last resort: split by word count."""
        words = text.split()
        chunks = []
        step = max(1, self.chunk_size - self.overlap)
        for i in range(0, len(words), step):
            chunk_words = words[i:i + self.chunk_size]
            chunks.append(" ".join(chunk_words))
        return chunks

    def _chunk_table(self, table: Dict, source_url: str, doc_title: str) -> List[Dict]:
        """Convert a table into RAG chunks. Each chunk = table header + N rows."""
        headers = table.get("headers", [])
        rows = table.get("rows", [])
        title = table.get("title", "Table")
        chunks = []

        if not rows:
            return chunks

        # Represent table in text format
        header_line = " | ".join(headers) if headers else ""
        rows_per_chunk = 20  # rows per chunk

        for i in range(0, len(rows), rows_per_chunk):
            batch = rows[i:i + rows_per_chunk]
            row_lines = [" | ".join(str(c) for c in row) for row in batch]
            text_repr = f"Table: {title}\n"
            if header_line:
                text_repr += f"{header_line}\n{'---' * max(1, len(headers))}\n"
            text_repr += "\n".join(row_lines)

            chunk = self._make_chunk(
                text=text_repr,
                source_url=source_url,
                doc_title=doc_title,
                section_heading=title,
                content_type="table",
                chunk_index=i // rows_per_chunk,
                total_chunks=(len(rows) + rows_per_chunk - 1) // rows_per_chunk,
                table_title=title,
                table_row_start=i + 1,
                table_row_end=min(i + rows_per_chunk, len(rows)),
            )
            chunks.append(chunk)

        return chunks

    def _make_chunk(self, text: str, source_url: str, doc_title: str,
                    section_heading: Optional[str] = None,
                    content_type: str = "text",
                    chunk_index: int = 0,
                    total_chunks: int = 1,
                    **extra_metadata) -> Dict:
        """Create a single chunk dict with full metadata."""
        chunk_id = hashlib.sha256(
            f"{source_url}:{section_heading}:{chunk_index}:{text[:100]}".encode()
        ).hexdigest()[:16]

        chunk = {
            "id": chunk_id,
            "text": text,
            "metadata": {
                "source_url": source_url,
                "document_title": doc_title,
                "section_heading": section_heading or "",
                "content_type": content_type,
                "chunk_index": chunk_index,
                "total_chunks": total_chunks,
                "approx_tokens": _approx_tokens(text),
                **extra_metadata,
            },
        }
        return chunk

    def _extract_page_num(self, text: str) -> Optional[int]:
        """Extract page number from text like [Page 5]."""
        match = re.search(r"\[Page (\d+)\]", text)
        if match:
            return int(match.group(1))
        return None
