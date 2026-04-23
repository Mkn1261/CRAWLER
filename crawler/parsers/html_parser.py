"""
crawler/parsers/html_parser.py — HTML page parsing for BIS website
"""

import logging
import re
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, NavigableString, Tag

logger = logging.getLogger("bis_crawler.html_parser")


class HTMLParser:
    """
    Parses BIS HTML pages, extracting:
    - Main content text
    - Navigation links
    - Tables (structured)
    - Metadata (title, date, department, breadcrumb)
    - Downloadable document links
    - Announcements / notices
    """

    # CSS selectors for BIS website structure
    CONTENT_SELECTORS = [
        "main",
        "article",
        "#content",
        ".entry-content",
        ".page-content",
        ".post-content",
        "#main-content",
        ".container .content",
        ".wpb_content_element",
        ".vc_column-inner",
    ]

    SKIP_SELECTORS = [
        "header", "footer", "nav",
        ".breadcrumb", ".pagination",
        ".sidebar", ".widget",
        "script", "style", "noscript",
        ".cookie-notice", ".back-to-top",
    ]

    def __init__(self, config):
        self.config = config

    def parse(self, url: str, raw_html: bytes) -> Dict:
        """Parse HTML and return structured page data."""
        try:
            soup = BeautifulSoup(raw_html, "lxml")
        except Exception:
            soup = BeautifulSoup(raw_html, "html.parser")

        # Extract metadata
        title = self._extract_title(soup)
        description = self._extract_meta(soup, "description")
        keywords = self._extract_meta(soup, "keywords")
        pub_date = self._extract_date(soup, url)
        breadcrumb = self._extract_breadcrumb(soup)
        department = self._infer_department(url, breadcrumb)

        # Remove noise elements
        for selector in self.SKIP_SELECTORS:
            for el in soup.select(selector):
                el.decompose()

        # Extract main content
        content_el = self._find_content_element(soup)
        text_sections = self._extract_text_sections(content_el or soup)
        tables = self._extract_tables(content_el or soup, url)
        links = self._extract_links(soup, url)
        doc_links = self._extract_document_links(links)
        notices = self._extract_notices(soup)

        return {
            "url": url,
            "title": title,
            "description": description,
            "keywords": keywords,
            "pub_date": pub_date,
            "breadcrumb": breadcrumb,
            "department": department,
            "content_type": "html",
            "sections": text_sections,
            "tables": tables,
            "links": [l["href"] for l in links],
            "document_links": doc_links,
            "notices": notices,
            "full_text": self._join_sections(text_sections),
        }

    def _extract_title(self, soup: BeautifulSoup) -> str:
        # Try og:title, h1, then <title>
        og = soup.find("meta", property="og:title")
        if og and og.get("content"):
            return og["content"].strip()

        h1 = soup.find("h1")
        if h1:
            return h1.get_text(strip=True)

        title_tag = soup.find("title")
        if title_tag:
            text = title_tag.get_text(strip=True)
            # Remove site name suffix like "| BIS"
            text = re.sub(r"\s*[|\-–]\s*(BIS|Bureau of Indian Standards).*$", "", text, flags=re.I)
            return text.strip()

        return "Untitled"

    def _extract_meta(self, soup: BeautifulSoup, name: str) -> str:
        tag = soup.find("meta", attrs={"name": name})
        if tag and tag.get("content"):
            return tag["content"].strip()
        return ""

    def _extract_date(self, soup: BeautifulSoup, url: str) -> Optional[str]:
        # Look for date in meta tags
        for attr in ["article:published_time", "article:modified_time", "og:updated_time"]:
            tag = soup.find("meta", property=attr)
            if tag and tag.get("content"):
                return tag["content"][:10]

        # Look for date in URL
        date_match = re.search(r"(\d{4})[/-](\d{2})[/-](\d{2})", url)
        if date_match:
            return f"{date_match.group(1)}-{date_match.group(2)}-{date_match.group(3)}"

        # Look for visible date text
        date_el = soup.find(class_=re.compile(r"date|published|posted", re.I))
        if date_el:
            text = date_el.get_text(strip=True)
            date_match = re.search(r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}", text)
            if date_match:
                return date_match.group(0)

        return None

    def _extract_breadcrumb(self, soup: BeautifulSoup) -> List[str]:
        crumb_el = soup.find(class_=re.compile(r"breadcrumb", re.I))
        if not crumb_el:
            return []
        items = []
        for item in crumb_el.find_all(["a", "span", "li"]):
            text = item.get_text(strip=True)
            if text and text not in items and text != "›" and text != ">":
                items.append(text)
        return items

    def _infer_department(self, url: str, breadcrumb: List[str]) -> str:
        """Infer BIS department from URL path."""
        url_lower = url.lower()
        mapping = {
            "product-certification": "Product Certification Department",
            "hallmark": "Hallmarking Department",
            "standards": "Standards Formulation Department",
            "rti": "RTI",
            "act-rules": "Legal & Regulatory",
            "scheme-": "Certification Schemes",
            "compulsory-registration": "Compulsory Registration Scheme",
            "foreign-manufacturer": "Foreign Manufacturers Certification",
            "management-system": "Management System Certification",
            "eco-mark": "Eco Mark Scheme",
            "laboratories": "Laboratories",
            "the-bureau": "Bureau Administration",
        }
        for key, dept in mapping.items():
            if key in url_lower:
                return dept
        if breadcrumb:
            return breadcrumb[1] if len(breadcrumb) > 1 else breadcrumb[0]
        return "General"

    def _find_content_element(self, soup: BeautifulSoup) -> Optional[Tag]:
        for selector in self.CONTENT_SELECTORS:
            el = soup.select_one(selector)
            if el:
                return el
        return None

    def _extract_text_sections(self, el: Tag) -> List[Dict]:
        """Extract text organized by heading sections."""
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

        for child in el.descendants:
            if not isinstance(child, (Tag, NavigableString)):
                continue

            if isinstance(child, Tag):
                if child.name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                    flush()
                    current_text = []
                    current_heading = child.get_text(strip=True)
                elif child.name in ("p", "li", "td", "th", "div"):
                    text = child.get_text(separator=" ", strip=True)
                    if text and not self._is_noise(text):
                        current_text.append(text)

        flush()
        return sections

    def _is_noise(self, text: str) -> bool:
        """Detect boilerplate/noise text."""
        noise_patterns = [
            r"^[\s\d]+$",
            r"^\s*$",
            r"^(home|next|prev|back|top|more|read more|click here|download)$",
        ]
        t = text.strip().lower()
        if len(t) < 3:
            return True
        for p in noise_patterns:
            if re.match(p, t, re.I):
                return True
        return False

    def _extract_tables(self, el: Tag, base_url: str) -> List[Dict]:
        """Extract tables as structured data."""
        tables = []
        for i, table in enumerate(el.find_all("table")):
            table_data = self._parse_table(table, i, base_url)
            if table_data:
                tables.append(table_data)
        return tables

    def _parse_table(self, table: Tag, index: int, base_url: str) -> Optional[Dict]:
        """Parse a single HTML table."""
        # Find caption / title
        caption = table.find("caption")
        title = caption.get_text(strip=True) if caption else f"Table {index + 1}"

        # Find headers
        headers = []
        thead = table.find("thead")
        if thead:
            header_row = thead.find("tr")
            if header_row:
                headers = [th.get_text(strip=True) for th in header_row.find_all(["th", "td"])]

        # If no thead, treat first row as headers
        rows_data = []
        tbody = table.find("tbody") or table
        all_rows = tbody.find_all("tr")

        if not headers and all_rows:
            first_row = all_rows[0]
            headers = [td.get_text(strip=True) for td in first_row.find_all(["th", "td"])]
            all_rows = all_rows[1:]

        # Extract data rows
        for row in all_rows:
            cells = [td.get_text(strip=True) for td in row.find_all(["td", "th"])]
            if any(cells):  # skip empty rows
                rows_data.append(cells)

        if not rows_data:
            return None

        return {
            "title": title,
            "headers": headers,
            "rows": rows_data,
            "source_url": base_url,
            "row_count": len(rows_data),
            "col_count": len(headers) if headers else (len(rows_data[0]) if rows_data else 0),
        }

    def _extract_links(self, soup: BeautifulSoup, base_url: str) -> List[Dict]:
        """Extract all anchor links."""
        links = []
        seen = set()
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if not href or href in seen:
                continue
            seen.add(href)
            text = a.get_text(strip=True)
            full_url = urljoin(base_url, href)
            links.append({
                "href": full_url,
                "text": text,
                "title": a.get("title", ""),
            })
        return links

    def _extract_document_links(self, links: List[Dict]) -> List[Dict]:
        """Filter links pointing to downloadable documents."""
        doc_exts = {".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".csv"}
        return [
            l for l in links
            if any(l["href"].lower().split("?")[0].endswith(ext) for ext in doc_exts)
        ]

    def _extract_notices(self, soup: BeautifulSoup) -> List[Dict]:
        """Extract announcements, notices, what's-new items."""
        notices = []
        notice_classes = re.compile(r"notice|announcement|news|alert|notification|whats-new", re.I)

        for el in soup.find_all(class_=notice_classes):
            title_el = el.find(["h2", "h3", "h4", "strong", "a"])
            title = title_el.get_text(strip=True) if title_el else ""
            text = el.get_text(separator=" ", strip=True)
            link_el = el.find("a", href=True)
            link = link_el["href"] if link_el else None

            if text:
                notices.append({
                    "title": title,
                    "text": text[:500],
                    "link": link,
                })

        return notices

    def _join_sections(self, sections: List[Dict]) -> str:
        """Join all section texts into one string."""
        parts = []
        for s in sections:
            if s.get("heading"):
                parts.append(f"## {s['heading']}")
            parts.append(s.get("text", ""))
        return "\n\n".join(parts)
