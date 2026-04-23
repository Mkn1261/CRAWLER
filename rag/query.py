"""
rag/query.py — Query the BIS knowledge base using FAISS or ChromaDB

Usage:
    python -m rag.query "What are the requirements for ISI mark certification?"
    python -m rag.query "List hallmarking scheme procedures" --db chroma --top-k 10
"""

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import List, Dict, Optional

logger = logging.getLogger("bis_rag.query")


class BISRetriever:
    """
    Semantic retriever over the BIS knowledge base.
    Supports FAISS and ChromaDB backends.
    """

    def __init__(self, db: str = "faiss",
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.db = db
        self.model = self._load_model(model_name)
        self._index = None
        self._chroma_collection = None
        self._meta = None

        if db == "faiss":
            self._load_faiss()
        elif db == "chroma":
            self._load_chroma()

    def _load_model(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
            return SentenceTransformer(model_name)
        except ImportError:
            logger.error("sentence-transformers not installed: pip install sentence-transformers")
            sys.exit(1)

    def _load_faiss(self):
        try:
            import faiss
            import numpy as np
        except ImportError:
            logger.error("faiss-cpu not installed: pip install faiss-cpu")
            sys.exit(1)

        index_path = "output/faiss_index/index.faiss"
        meta_path = "output/faiss_index/chunks_meta.pkl"

        if not Path(index_path).exists():
            logger.error(f"FAISS index not found at {index_path}. Run ingest.py first.")
            sys.exit(1)

        self._index = faiss.read_index(index_path)
        with open(meta_path, "rb") as f:
            self._meta = pickle.load(f)
        logger.info(f"FAISS index loaded: {self._index.ntotal} vectors")

    def _load_chroma(self):
        try:
            import chromadb
        except ImportError:
            logger.error("chromadb not installed: pip install chromadb")
            sys.exit(1)

        client = chromadb.PersistentClient(path="output/chroma_db")
        self._chroma_collection = client.get_collection("bis_knowledge")
        logger.info("ChromaDB collection loaded")

    def search(self, query: str, top_k: int = 5,
               filter_dept: Optional[str] = None) -> List[Dict]:
        """
        Search for relevant chunks matching the query.
        Returns list of results with text, metadata, and score.
        """
        query_vec = self.model.encode([query], normalize_embeddings=True)

        if self.db == "faiss":
            return self._search_faiss(query_vec, top_k, filter_dept)
        elif self.db == "chroma":
            return self._search_chroma(query, query_vec, top_k, filter_dept)
        return []

    def _search_faiss(self, query_vec, top_k: int, filter_dept: Optional[str]) -> List[Dict]:
        import numpy as np

        scores, indices = self._index.search(
            query_vec.astype("float32"),
            top_k * (3 if filter_dept else 1)  # over-fetch if filtering
        )

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            meta = self._meta["metadata"][idx]
            text = self._meta["texts"][idx]
            chunk_id = self._meta["ids"][idx]

            if filter_dept and filter_dept.lower() not in meta.get("department", "").lower():
                continue

            results.append({
                "id": chunk_id,
                "score": float(score),
                "text": text,
                "metadata": meta,
            })
            if len(results) >= top_k:
                break

        return results

    def _search_chroma(self, query: str, query_vec, top_k: int,
                       filter_dept: Optional[str]) -> List[Dict]:
        where = None
        if filter_dept:
            where = {"department": {"$contains": filter_dept}}

        results = self._chroma_collection.query(
            query_embeddings=[query_vec[0].tolist()],
            n_results=top_k,
            where=where,
        )

        output = []
        for i, doc in enumerate(results["documents"][0]):
            output.append({
                "id": results["ids"][0][i],
                "score": 1 - results["distances"][0][i],  # convert distance to similarity
                "text": doc,
                "metadata": results["metadatas"][0][i],
            })
        return output

    def format_results(self, query: str, results: List[Dict]) -> str:
        """Format search results for display."""
        lines = [
            f"\nQuery: {query}",
            "=" * 60,
        ]
        for i, r in enumerate(results, 1):
            meta = r["metadata"]
            lines += [
                f"\n[{i}] Score: {r['score']:.3f}",
                f"    Source  : {meta.get('source_url', 'N/A')}",
                f"    Title   : {meta.get('document_title', 'N/A')}",
                f"    Section : {meta.get('section_heading', 'N/A')}",
                f"    Type    : {meta.get('content_type', 'N/A')}",
                f"    Dept    : {meta.get('department', 'N/A')}",
                "",
                f"    {r['text'][:400]}{'...' if len(r['text']) > 400 else ''}",
                "-" * 60,
            ]
        return "\n".join(lines)


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="Query BIS knowledge base")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--db", choices=["faiss", "chroma"], default="faiss")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results")
    parser.add_argument("--dept", help="Filter by department")
    parser.add_argument("--model",
                        default="sentence-transformers/all-MiniLM-L6-v2",
                        help="Embedding model")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    args = parser.parse_args()

    retriever = BISRetriever(db=args.db, model_name=args.model)
    results = retriever.search(args.query, top_k=args.top_k, filter_dept=args.dept)

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        print(retriever.format_results(args.query, results))


if __name__ == "__main__":
    main()
