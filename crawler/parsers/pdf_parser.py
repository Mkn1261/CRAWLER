"""
crawler/parsers/pdf_parser.py — PDF parsing with text extraction and OCR fallback
"""

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("bis_crawler.pdf_parser")


class PDFParser:
    """
    Parse PDF documents using pdfplumber (text-based PDFs) with
    pytesseract + pdf2image OCR fallback for scanned documents.

    Extracts:
    - Full text with section structure
    - Tables
    - Page-level metadata
    - Document-level metadata (title, author, creation date)
    """

    def __init__(self, config):
        self.config = config
        self._check_dependencies()

    def _check_dependencies(self):
        """Warn if optional dependencies are missing."""
        try:
            import pdfplumber
            self._has_pdfplumber = True
        except ImportError:
            logger.warning("pdfplumber not installed. Install: pip install pdfplumber")
            self._has_pdfplumber = False

        try:
            import pytesseract
            from PIL import Image
            self._has_ocr = True
        except ImportError:
            logger.warning("pytesseract/PIL not installed. OCR disabled. "
                          "Install: pip install pytesseract Pillow pdf2image")
            self._has_ocr = False

    def parse(self, pdf_path: str, source_url: str) -> Dict:
        """Parse a PDF file and return structured data."""
        if not self._has_pdfplumber:
            return self._minimal_parse(pdf_path, source_url)

        import pdfplumber

        result = {
            "url": source_url,
            "file_path": pdf_path,
            "content_type": "pdf",
            "sections": [],
            "tables": [],
            "pages": [],
            "full_text": "",
            "page_count": 0,
            "title": Path(pdf_path).stem.replace("-", " ").replace("_", " ").title(),
            "author": "",
            "creation_date": "",
            "is_scanned": False,
        }

        try:
            with pdfplumber.open(pdf_path) as pdf:
                # Extract metadata
                meta = pdf.metadata or {}
                result["title"] = (
                    meta.get("Title") or
                    meta.get("Subject") or
                    result["title"]
                )
                result["author"] = meta.get("Author", "")
                result["creation_date"] = str(meta.get("CreationDate", ""))
                result["page_count"] = len(pdf.pages)

                all_text_parts = []
                total_chars = 0

                for page_num, page in enumerate(pdf.pages, start=1):
                    page_text = page.extract_text() or ""
                    total_chars += len(page_text)

                    # Detect scanned page (very little text extracted)
                    if len(page_text.strip()) < 50 and self.config.enable_ocr and self._has_ocr:
                        logger.debug(f"Page {page_num} appears scanned, applying OCR")
                        page_text = self._ocr_page(pdf_path, page_num - 1)
                        result["is_scanned"] = True

                    # Extract tables from this page
                    page_tables = page.extract_tables() or []
                    for ti, tbl in enumerate(page_tables):
                        parsed_table = self._process_raw_table(
                            tbl, f"Page {page_num} Table {ti+1}", source_url, page_num
                        )
                        if parsed_table:
                            result["tables"].append(parsed_table)

                    page_data = {
                        "page_num": page_num,
                        "text": page_text,
                        "char_count": len(page_text),
                    }
                    result["pages"].append(page_data)

                    if page_text.strip():
                        all_text_parts.append(f"[Page {page_num}]\n{page_text}")

                full_text = "\n\n".join(all_text_parts)
                result["full_text"] = full_text

                # If nearly all pages were scanned and OCR unavailable, log it
                if total_chars < 100 and not self._has_ocr:
                    logger.warning(f"Scanned PDF with no OCR available: {source_url}")
                    result["is_scanned"] = True

                # Extract sections from full text
                result["sections"] = self._extract_sections(full_text)

        except Exception as e:
            logger.error(f"pdfplumber error on {pdf_path}: {e}")
            # Try fallback
            result = self._pypdf_fallback(pdf_path, source_url, result)

        return result

    def _pypdf_fallback(self, pdf_path: str, source_url: str, result: Dict) -> Dict:
        """Fallback parser using PyPDF2."""
        try:
            import PyPDF2
            with open(pdf_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                result["page_count"] = len(reader.pages)
                texts = []
                for i, page in enumerate(reader.pages):
                    text = page.extract_text() or ""
                    texts.append(f"[Page {i+1}]\n{text}")
                result["full_text"] = "\n\n".join(texts)
                result["sections"] = self._extract_sections(result["full_text"])
        except Exception as e2:
            logger.error(f"PyPDF2 fallback also failed for {pdf_path}: {e2}")
        return result

    def _minimal_parse(self, pdf_path: str, source_url: str) -> Dict:
        """Minimal parse when pdfplumber is not available."""
        return {
            "url": source_url,
            "file_path": pdf_path,
            "content_type": "pdf",
            "sections": [],
            "tables": [],
            "pages": [],
            "full_text": f"[PDF not parsed - pdfplumber missing: {pdf_path}]",
            "page_count": 0,
            "title": Path(pdf_path).stem,
            "is_scanned": False,
        }

    def _ocr_page(self, pdf_path: str, page_index: int) -> str:
        """Apply OCR to a single PDF page using pdf2image + tesseract."""
        try:
            from pdf2image import convert_from_path
            import pytesseract

            images = convert_from_path(
                pdf_path,
                first_page=page_index + 1,
                last_page=page_index + 1,
                dpi=300,
            )
            if images:
                text = pytesseract.image_to_string(
                    images[0],
                    lang="eng",
                    config="--psm 3"
                )
                return text
        except Exception as e:
            logger.warning(f"OCR failed for page {page_index}: {e}")
        return ""

    def _process_raw_table(
        self,
        raw_table: List[List],
        title: str,
        source_url: str,
        page_num: int,
    ) -> Optional[Dict]:
        """Convert pdfplumber raw table to structured format."""
        if not raw_table or len(raw_table) < 2:
            return None

        # Clean cells
        def clean_cell(c):
            if c is None:
                return ""
            return str(c).strip().replace("\n", " ")

        cleaned = [[clean_cell(cell) for cell in row] for row in raw_table]
        headers = cleaned[0]
        rows = cleaned[1:]

        # Filter completely empty rows
        rows = [r for r in rows if any(c.strip() for c in r)]

        if not rows:
            return None

        return {
            "title": title,
            "headers": headers,
            "rows": rows,
            "source_url": source_url,
            "page_num": page_num,
            "row_count": len(rows),
            "col_count": len(headers),
        }

    def _extract_sections(self, full_text: str) -> List[Dict]:
        """
        Extract hierarchical sections from PDF full text.
        Heuristic: lines in ALL CAPS or starting with numbering like "1.", "1.1" are headings.
        """
        lines = full_text.split("\n")
        sections = []
        current_heading = None
        current_text = []

        def flush():
            text = " ".join(current_text).strip()
            if text:
                sections.append({
                    "heading": current_heading,
                    "text": text,
                })

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            if self._is_heading(stripped):
                flush()
                current_text = []
                current_heading = stripped
            else:
                current_text.append(stripped)

        flush()

        # Fallback: if no sections detected, return whole text as one section
        if not sections and full_text.strip():
            sections = [{"heading": None, "text": full_text.strip()}]

        return sections

    def _is_heading(self, line: str) -> bool:
        """Heuristic to detect headings in PDF text."""
        # All caps line (short)
        if line.isupper() and 3 < len(line) < 120:
            return True
        # Numbered heading like "1.", "1.1", "CHAPTER 1", "Section 2.3"
        if re.match(r"^(chapter\s+\d+|section\s+[\d.]+|\d+\.\s+[A-Z])", line, re.I):
            return True
        # Short title-case line
        if (
            len(line) < 80 and
            line == line.title() and
            not line.endswith((".", ",", ";", ":")) and
            len(line.split()) >= 2
        ):
            return True
        return False
