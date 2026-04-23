"""
rag/ask.py — Ask questions about BIS using FAISS embeddings + Groq LLM
Supports multi-turn conversation memory via ask_with_history()
"""

import argparse
import json
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import List, Dict, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("bis_rag.ask")


def load_env():
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ[key.strip()] = val.strip()


class FAISSRetriever:
    def __init__(self, index_dir: str = "output/faiss_index",
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.index_dir = Path(index_dir)
        self._load_model(model_name)
        self._load_index()

    def _load_model(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {model_name}")
            self.model = SentenceTransformer(model_name)
        except ImportError:
            logger.error("Run: pip install sentence-transformers")
            sys.exit(1)

    def _load_index(self):
        try:
            import faiss
        except ImportError:
            logger.error("Run: pip install faiss-cpu")
            sys.exit(1)

        index_path = self.index_dir / "index.faiss"
        meta_path  = self.index_dir / "chunks_meta.pkl"

        if not index_path.exists():
            logger.error(
                f"FAISS index not found at {index_path}\n"
                "Run:  cat output/chunks/*.jsonl > output/vector_chunks.jsonl\n"
                "Then: python -m rag.ingest --db faiss --chunks output/vector_chunks.jsonl"
            )
            sys.exit(1)

        self.index = faiss.read_index(str(index_path))
        with open(meta_path, "rb") as f:
            self.meta = pickle.load(f)

        logger.info(f"FAISS index loaded: {self.index.ntotal:,} vectors")

    def retrieve(self, query: str, top_k: int = 6) -> List[Dict]:
        vec = self.model.encode([query], normalize_embeddings=True).astype("float32")
        scores, indices = self.index.search(vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append({
                "score":    float(score),
                "text":     self.meta["texts"][idx],
                "metadata": self.meta["metadata"][idx],
                "id":       self.meta["ids"][idx],
            })
        return results


class GroqLLM:
    MODEL = "llama-3.3-70b-versatile"

    SYSTEM_PROMPT = """You are an expert assistant for the Bureau of Indian Standards (BIS), India.

You are having a multi-turn conversation. You have access to:
1. The current question
2. Fresh context excerpts retrieved from official BIS documents
3. The full history of this conversation

STRICT RULES:

1. Answer using ONLY information from the provided BIS document context OR previously established facts in this conversation.
2. For follow-up questions (e.g. "tell me more", "what about fees?", "elaborate on that"), use the conversation history to understand what is being referred to.
3. Never use outside knowledge. Never hallucinate facts, numbers, dates, or procedures.
4. Always cite the source URL and document title for every key fact.
5. If a follow-up question cannot be answered from context or conversation history, say:
   "The provided BIS documents do not contain sufficient information to answer this."
6. Keep answers clear, structured, and factual.

RESPONSE FORMAT:

1. Provide the answer using only the provided BIS context.
2. Include citations with source URL and document title.
3. Structure the answer in clear paragraphs or bullet points if needed.

FOLLOW-UP QUESTIONS:

At the end of every response, generate **2–3 relevant follow-up questions** that the user could ask next.  
These questions must:
- Be related to the current topic.
- Be answerable using BIS documents.
- Help the user explore the topic further.

Format them as:

Related Questions:
1. ...
2. ...
3. ..."""

    def __init__(self):
        load_env()
        self.api_key = os.environ.get("GROQ_API_KEY", "")
        if not self.api_key:
            logger.error(
                "GROQ_API_KEY not set.\n"
                "Get a free key at: https://console.groq.com\n"
                "Then: export GROQ_API_KEY=your_key_here"
            )
            sys.exit(1)
        try:
            from groq import Groq
            self.client = Groq(api_key=self.api_key)
        except ImportError:
            logger.error("Run: pip install groq")
            sys.exit(1)

    def build_context(self, chunks: List[Dict]) -> str:
        parts = []
        for i, chunk in enumerate(chunks, 1):
            meta = chunk["metadata"]
            source_url   = meta.get("source_url", "N/A")
            doc_title    = meta.get("document_title", "N/A")
            section      = meta.get("section_heading", "")
            content_type = meta.get("content_type", "")
            page         = meta.get("page_num", "")

            source_line = f"Source URL: {source_url}"
            if doc_title and doc_title != "N/A":
                source_line += f"\nDocument: {doc_title}"
            if section:
                source_line += f"\nSection: {section}"
            if page:
                source_line += f"\nPage: {page}"
            if content_type:
                source_line += f"\nType: {content_type}"

            parts.append(
                f"--- CONTEXT EXCERPT [{i}] ---\n"
                f"{source_line}\n\n"
                f"{chunk['text'].strip()}\n"
            )
        return "\n".join(parts)

    def ask_with_history(self, history: List[Dict]) -> str:
        """Multi-turn: send full conversation history to Groq."""
        messages = [{"role": "system", "content": self.SYSTEM_PROMPT}] + history
        response = self.client.chat.completions.create(
            model=self.MODEL,
            messages=messages,
            temperature=0.0,
            max_tokens=2048,
        )
        return response.choices[0].message.content.strip()

    def ask(self, question: str, chunks: List[Dict]) -> str:
        """Single-turn ask (used by CLI)."""
        if not chunks:
            return "No relevant documents found in the BIS knowledge base for this question."
        context = self.build_context(chunks)
        user_message = (
            f"CONTEXT FROM BIS DOCUMENTS:\n\n{context}\n\n"
            f"QUESTION: {question}\n\n"
            "Answer using ONLY the context above. "
            "Cite the source URL for every fact. "
            "If context is insufficient, say so clearly."
        )
        return self.ask_with_history([{"role": "user", "content": user_message}])


def print_answer(question: str, answer: str, chunks: List[Dict]):
    print("\n" + "═" * 70)
    print(f"  QUESTION: {question}")
    print("═" * 70)
    print(f"\n{answer}\n")
    print("─" * 70)
    print("  SOURCES USED")
    print("─" * 70)
    seen_urls = set()
    for i, chunk in enumerate(chunks, 1):
        meta  = chunk["metadata"]
        url   = meta.get("source_url", "N/A")
        title = meta.get("document_title", "N/A")
        sec   = meta.get("section_heading", "")
        score = chunk.get("score", 0)
        page  = meta.get("page_num", "")
        ctype = meta.get("content_type", "")
        if url in seen_urls:
            continue
        seen_urls.add(url)
        print(f"\n  [{i}] {title}")
        print(f"      URL     : {url}")
        if sec:   print(f"      Section : {sec}")
        if page:  print(f"      Page    : {page}")
        if ctype: print(f"      Type    : {ctype}")
        print(f"      Score   : {score:.3f}")
    print("\n" + "═" * 70 + "\n")


def print_json(question: str, answer: str, chunks: List[Dict]):
    output = {
        "question": question,
        "answer": answer,
        "sources": [
            {
                "rank": i,
                "score": c["score"],
                "source_url": c["metadata"].get("source_url", ""),
                "document_title": c["metadata"].get("document_title", ""),
                "section_heading": c["metadata"].get("section_heading", ""),
                "page_num": c["metadata"].get("page_num"),
                "content_type": c["metadata"].get("content_type", ""),
            }
            for i, c in enumerate(chunks, 1)
        ],
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="Ask BIS questions via CLI")
    parser.add_argument("question", help="Your question")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--index-dir", default="output/faiss_index")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--show-chunks", action="store_true")
    args = parser.parse_args()

    retriever = FAISSRetriever(index_dir=args.index_dir, model_name=args.model)
    llm       = GroqLLM()

    logger.info(f"Retrieving top {args.top_k} chunks for: '{args.question}'")
    chunks = retriever.retrieve(args.question, top_k=args.top_k)

    if not chunks:
        print("No relevant documents found.")
        sys.exit(0)

    if args.show_chunks:
        print("\n--- RAW RETRIEVED CHUNKS ---")
        for i, c in enumerate(chunks, 1):
            print(f"\n[{i}] score={c['score']:.3f} | {c['metadata'].get('source_url','')}")
            print(c["text"][:300] + "...")

    logger.info("Generating answer with Groq...")
    answer = llm.ask(args.question, chunks)

    if args.json:
        print_json(args.question, answer, chunks)
    else:
        print_answer(args.question, answer, chunks)


if __name__ == "__main__":
    main()