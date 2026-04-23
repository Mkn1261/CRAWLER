"""
crawler/parsers/doc_parser.py — Parse Word, Excel, PPT, CSV documents
"""

import csv
import io
import logging
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger("bis_crawler.doc_parser")


class DocParser:
    """
    Parse office documents:
    - .docx / .doc → python-docx
    - .xlsx / .xls → openpyxl / xlrd
    - .pptx        → python-pptx
    - .csv         → built-in csv
    - .rtf         → striprtf
    """

    def __init__(self, config):
        self.config = config

    def parse(self, file_path: str, source_url: str, content_type: str = "") -> Dict:
        """Dispatch to correct parser based on extension / content-type."""
        path = Path(file_path)
        ext = path.suffix.lower()

        base = {
            "url": source_url,
            "file_path": file_path,
            "title": path.stem.replace("-", " ").replace("_", " ").title(),
            "sections": [],
            "tables": [],
            "full_text": "",
        }

        try:
            if ext in (".docx", ".doc"):
                return {**base, **self._parse_word(file_path)}
            elif ext in (".xlsx", ".xls"):
                return {**base, **self._parse_excel(file_path, source_url)}
            elif ext in (".pptx", ".ppt"):
                return {**base, **self._parse_pptx(file_path)}
            elif ext == ".csv":
                return {**base, **self._parse_csv(file_path, source_url)}
            elif ext == ".rtf":
                return {**base, **self._parse_rtf(file_path)}
            else:
                logger.warning(f"Unknown document type: {ext} for {source_url}")
                return base
        except Exception as e:
            logger.error(f"Doc parse error ({ext}) for {source_url}: {e}")
            return base

    def _parse_word(self, file_path: str) -> Dict:
        """Parse Word documents using python-docx."""
        try:
            import docx
        except ImportError:
            logger.warning("python-docx not installed: pip install python-docx")
            return {"full_text": "[docx not parsed - python-docx missing]", "sections": [], "tables": []}

        doc = docx.Document(file_path)
        sections = []
        current_heading = None
        current_paras = []

        def flush():
            text = " ".join(current_paras).strip()
            if text:
                sections.append({"heading": current_heading, "text": text})

        for para in doc.paragraphs:
            if para.style.name.startswith("Heading"):
                flush()
                current_paras = []
                current_heading = para.text.strip()
            else:
                text = para.text.strip()
                if text:
                    current_paras.append(text)

        flush()

        # Extract tables
        tables = []
        for i, tbl in enumerate(doc.tables):
            rows = []
            for row in tbl.rows:
                cells = [cell.text.strip() for cell in row.cells]
                rows.append(cells)
            if rows:
                headers = rows[0]
                data_rows = rows[1:]
                tables.append({
                    "title": f"Table {i+1}",
                    "headers": headers,
                    "rows": data_rows,
                    "source_url": file_path,
                    "row_count": len(data_rows),
                    "col_count": len(headers),
                })

        full_text = "\n\n".join(
            (f"## {s['heading']}\n" if s['heading'] else "") + s['text']
            for s in sections
        )

        return {
            "content_type": "docx",
            "sections": sections,
            "tables": tables,
            "full_text": full_text,
        }

    def _parse_excel(self, file_path: str, source_url: str) -> Dict:
        """Parse Excel files using openpyxl."""
        try:
            import openpyxl
        except ImportError:
            logger.warning("openpyxl not installed: pip install openpyxl")
            return {"full_text": "[xlsx not parsed - openpyxl missing]", "sections": [], "tables": []}

        wb = openpyxl.load_workbook(file_path, data_only=True)
        tables = []
        text_parts = []

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = []
            for row in ws.iter_rows(values_only=True):
                cells = [str(c) if c is not None else "" for c in row]
                if any(c.strip() for c in cells):
                    rows.append(cells)

            if not rows:
                continue

            # Find first non-empty row as header
            headers = rows[0] if rows else []
            data_rows = rows[1:] if len(rows) > 1 else []

            tables.append({
                "title": sheet_name,
                "headers": headers,
                "rows": data_rows,
                "source_url": source_url,
                "row_count": len(data_rows),
                "col_count": len(headers),
            })

            # Also produce plain text representation
            if headers:
                text_parts.append(f"Sheet: {sheet_name}")
                text_parts.append(" | ".join(headers))
                for row in data_rows[:100]:  # limit text representation
                    text_parts.append(" | ".join(row))

        return {
            "content_type": "xlsx",
            "sections": [{"heading": t["title"], "text": ""} for t in tables],
            "tables": tables,
            "full_text": "\n".join(text_parts),
        }

    def _parse_pptx(self, file_path: str) -> Dict:
        """Parse PowerPoint files using python-pptx."""
        try:
            from pptx import Presentation
        except ImportError:
            logger.warning("python-pptx not installed: pip install python-pptx")
            return {"full_text": "[pptx not parsed - python-pptx missing]", "sections": [], "tables": []}

        prs = Presentation(file_path)
        sections = []

        for i, slide in enumerate(prs.slides, start=1):
            title = ""
            texts = []
            for shape in slide.shapes:
                if not shape.has_text_frame:
                    continue
                if shape.shape_type == 13:  # title
                    title = shape.text_frame.text.strip()
                else:
                    text = shape.text_frame.text.strip()
                    if text:
                        texts.append(text)

            if title or texts:
                sections.append({
                    "heading": title or f"Slide {i}",
                    "text": " ".join(texts),
                })

        full_text = "\n\n".join(
            f"## {s['heading']}\n{s['text']}" for s in sections
        )

        return {
            "content_type": "pptx",
            "sections": sections,
            "tables": [],
            "full_text": full_text,
        }

    def _parse_csv(self, file_path: str, source_url: str) -> Dict:
        """Parse CSV files."""
        rows = []
        try:
            with open(file_path, encoding="utf-8", errors="replace") as f:
                reader = csv.reader(f)
                for row in reader:
                    if any(c.strip() for c in row):
                        rows.append(row)
        except Exception as e:
            logger.error(f"CSV parse error: {e}")
            return {"full_text": "", "sections": [], "tables": []}

        headers = rows[0] if rows else []
        data_rows = rows[1:] if len(rows) > 1 else []

        table = {
            "title": Path(file_path).stem,
            "headers": headers,
            "rows": data_rows,
            "source_url": source_url,
            "row_count": len(data_rows),
            "col_count": len(headers),
        }

        text_lines = [" | ".join(headers)]
        for row in data_rows[:200]:
            text_lines.append(" | ".join(row))

        return {
            "content_type": "csv",
            "sections": [{"heading": Path(file_path).stem, "text": "\n".join(text_lines)}],
            "tables": [table],
            "full_text": "\n".join(text_lines),
        }

    def _parse_rtf(self, file_path: str) -> Dict:
        """Parse RTF files using striprtf."""
        try:
            from striprtf.striprtf import rtf_to_text
            with open(file_path, encoding="utf-8", errors="replace") as f:
                raw = f.read()
            text = rtf_to_text(raw)
            return {
                "content_type": "rtf",
                "sections": [{"heading": None, "text": text}],
                "tables": [],
                "full_text": text,
            }
        except ImportError:
            logger.warning("striprtf not installed: pip install striprtf")
            return {"full_text": "[rtf not parsed]", "sections": [], "tables": []}
        except Exception as e:
            logger.error(f"RTF parse error: {e}")
            return {"full_text": "", "sections": [], "tables": []}
