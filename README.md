# BIS Knowledge Base Crawler & RAG Pipeline

A complete system to crawl the [Bureau of Indian Standards (BIS)](https://www.bis.gov.in) website, download all documents and PDFs, extract and chunk text, and build a production-ready RAG (Retrieval-Augmented Generation) knowledge base.

;;; complete system 

---

## Features

| Feature | Detail |
|---|---|
| **Async crawler** | aiohttp + asyncio, configurable workers |
| **Priority queue** | Important BIS sections crawled first |
| **HTML extraction** | Text, tables, links, notices, metadata |
| **PDF parsing** | pdfplumber for text PDFs + OCR for scanned PDFs |
| **Office docs** | Word (.docx), Excel (.xlsx), PowerPoint (.pptx), CSV |
| **Table extraction** | HTML tables and PDF tables → structured JSON |
| **RAG chunking** | Token-aware overlapping chunks with rich metadata |
| **Deduplication** | URL + content hash deduplication |
| **Resume support** | Save/restore crawl state |
| **Vector DB** | FAISS (local), ChromaDB, or Pinecone |

---

## Quick Start

### 1. Install dependencies

```bash
# Python 3.10+
pip install -r requirements.txt

# System dependencies for OCR (optional but recommended)
# Ubuntu/Debian:
sudo apt-get install tesseract-ocr poppler-utils

# macOS:
brew install tesseract poppler
```

### 2. Run the crawler

```bash
# Full crawl (recommended settings)
python main.py --workers 8 --max-depth 10 --chunk-size 750

# Faster crawl with more workers
python main.py --workers 16 --max-depth 8

# Resume an interrupted crawl
python main.py --resume

# Dry run (URL discovery only, no downloads)
python main.py --dry-run

# Disable OCR (faster, misses scanned PDFs)
python main.py --no-ocr
```

### 3. Ingest into vector database

```bash
# FAISS (local, no setup required)
python -m rag.ingest --db faiss --chunks output/vector_chunks.jsonl

# ChromaDB (local persistent)
python -m rag.ingest --db chroma --chunks output/vector_chunks.jsonl

# Pinecone (cloud)
export PINECONE_API_KEY=your-api-key
python -m rag.ingest --db pinecone --chunks output/vector_chunks.jsonl --index bis-knowledge
```

### 4. Query the knowledge base

```bash
# Basic search
python -m rag.query "What are the requirements for ISI mark certification?"

# Filter by department
python -m rag.query "hallmarking procedure" --dept "Hallmarking"

# Return more results
python -m rag.query "BIS Act provisions" --top-k 10

# JSON output (for programmatic use)
python -m rag.query "compulsory registration scheme" --json
```

---

## Output Structure

```
output/
├── metadata.json              ← Master index of all documents
├── vector_chunks.jsonl        ← All RAG chunks (vector DB ready)
├── vector_chunks_sample.json  ← First 100 chunks (preview)
├── crawl_summary.json         ← Statistics and summary
├── crawl_report.txt           ← Human-readable report
│
├── documents/
│   ├── html/                  ← Raw HTML files
│   ├── pdf/                   ← All downloaded PDFs
│   ├── other/                 ← Word, Excel, PPT, CSV files
│   └── tables/                ← Extracted tables as JSON
│
├── parsed/                    ← Parsed document data (JSON)
├── chunks/                    ← Per-document chunk files (JSONL)
│
└── faiss_index/               ← FAISS vector index (after ingestion)
    ├── index.faiss
    └── chunks_meta.pkl

state/                         ← Crawler state (for resume)
logs/
└── crawler.log
```

---

## Chunk Schema

Every chunk in `vector_chunks.jsonl` follows this schema:

```json
{
  "id": "a3f9c12d1b4e",
  "text": "The ISI Mark Certification Scheme requires manufacturers to...",
  "metadata": {
    "source_url": "https://www.bis.gov.in/product-certification/...",
    "document_title": "Product Certification Process",
    "section_heading": "Application Procedure",
    "content_type": "pdf",
    "chunk_index": 2,
    "total_chunks": 8,
    "approx_tokens": 680,
    "department": "Product Certification Department",
    "pub_date": "2023-11-15",
    "page_num": 5
  }
}
```

---

## Metadata Index Schema

Each entry in `metadata.json`:

```json
{
  "id": "a3f9c12d",
  "title": "Product Certification Manual",
  "url": "https://www.bis.gov.in/...",
  "content_type": "pdf",
  "department": "Product Certification Department",
  "pub_date": "2023-11-15",
  "page_count": 42,
  "table_count": 3,
  "section_count": 12,
  "char_count": 85000,
  "is_scanned": false,
  "crawled_at": "2024-01-15T10:30:00"
}
```

---

## Configuration

Key settings in `crawler/config.py` (also available as CLI flags):

| Parameter | Default | Description |
|---|---|---|
| `max_depth` | 10 | Maximum link depth to follow |
| `max_workers` | 8 | Concurrent async workers |
| `chunk_size` | 750 | Target tokens per RAG chunk |
| `chunk_overlap` | 100 | Overlap tokens between chunks |
| `request_delay` | 0.5s | Delay between requests per worker |
| `max_retries` | 3 | HTTP retry attempts |
| `enable_ocr` | True | OCR scanned PDFs |
| `max_pdf_size_mb` | 100 | Skip PDFs larger than this |

---

## BIS Sections Covered

The crawler systematically covers all major BIS website sections:

- **Bureau Structure** — Organization, leadership, departments
- **Product Certification** — ISI mark, Scheme I–XI, application procedures
- **Compulsory Registration Scheme (CRS)** — Electronics, IT products
- **Foreign Manufacturers Certification (FMCS)**
- **Management System Certification (MSC)** — ISO 9001, 14001, etc.
- **Hallmarking** — Gold, silver, jewelry standards
- **Standards** — Indian Standards catalog, formulation process
- **RTI** — Right to Information documents
- **Acts & Regulations** — BIS Act 2016, Rules, QCO notifications
- **What's New** — Latest announcements, notifications, gazette orders
- **Laboratories** — Recognized and NABL-accredited labs
- **Eco Mark Scheme**
- **All PDF documents** in `/wp-content/uploads/`

---

## Performance Estimates

| Metric | Estimate |
|---|---|
| Total pages | 5,000–15,000 |
| Total documents | 2,000–8,000 |
| Total PDFs | 1,000–5,000 |
| Total chunks | 100,000–500,000 |
| Crawl time (8 workers) | 4–12 hours |
| Storage (raw + parsed) | 10–50 GB |
| Vector index (FAISS) | 500 MB–2 GB |

---

## Integration with LLM Frameworks

The `vector_chunks.jsonl` output is compatible with:

- **LangChain** — Use `JSONLoader` or `FAISS.load_local()`
- **LlamaIndex** — Use `JSONReader` or direct vector store
- **Haystack** — Use `InMemoryDocumentStore` or `FAISSDocumentStore`
- **Custom** — Direct embedding + FAISS/Chroma query

---

## Legal & Ethical Notes

- This crawler includes `User-Agent` identification
- Respects HTTP rate limiting (0.5s delay per worker)
- BIS website content is government-published and publicly accessible
- For commercial use, verify BIS terms of use


