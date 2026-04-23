"""
rag/ingest.py — Load crawler output into a vector database for RAG

Supports:
  - FAISS (local, free)
  - Pinecone (cloud)
  - Weaviate (cloud/local)
  - ChromaDB (local)

Usage:
    python -m rag.ingest --db faiss --chunks output/vector_chunks.jsonl
    python -m rag.ingest --db chroma --chunks output/vector_chunks.jsonl
    python -m rag.ingest --db pinecone --chunks output/vector_chunks.jsonl --index bis-knowledge
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Dict

logger = logging.getLogger("bis_rag.ingest")


def load_chunks(jsonl_path: str) -> List[Dict]:
    """Load all chunks from JSONL file."""
    chunks = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    logger.info(f"Loaded {len(chunks)} chunks from {jsonl_path}")
    return chunks


def get_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Create a sentence-transformers embedding model."""
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
        logger.info(f"Embedding model loaded: {model_name}")
        return model
    except ImportError:
        logger.error("sentence-transformers not installed: pip install sentence-transformers")
        sys.exit(1)


def embed_chunks(chunks: List[Dict], model, batch_size: int = 64) -> List:
    """Embed all chunk texts in batches."""
    texts = [c["text"] for c in chunks]
    logger.info(f"Embedding {len(texts)} chunks (batch_size={batch_size})...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    return embeddings


def ingest_faiss(chunks: List[Dict], embeddings, output_dir: str = "output/faiss_index"):
    """Build and save a FAISS index."""
    try:
        import faiss
        import numpy as np
        import pickle
    except ImportError:
        logger.error("faiss-cpu not installed: pip install faiss-cpu")
        sys.exit(1)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    vectors = np.array(embeddings).astype("float32")
    dim = vectors.shape[1]

    index = faiss.IndexFlatIP(dim)  # Inner product (cosine with normalized vectors)
    index.add(vectors)

    # Save index
    faiss.write_index(index, f"{output_dir}/index.faiss")

    # Save chunk metadata alongside index
    metadata = [c["metadata"] for c in chunks]
    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]

    with open(f"{output_dir}/chunks_meta.pkl", "wb") as f:
        pickle.dump({"ids": ids, "texts": texts, "metadata": metadata}, f)

    logger.info(f"FAISS index saved: {index.ntotal} vectors → {output_dir}/")


def ingest_chroma(chunks: List[Dict], embeddings, collection_name: str = "bis_knowledge"):
    """Ingest into ChromaDB."""
    try:
        import chromadb
        import numpy as np
    except ImportError:
        logger.error("chromadb not installed: pip install chromadb")
        sys.exit(1)

    client = chromadb.PersistentClient(path="output/chroma_db")
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # Upsert in batches
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        batch_embeddings = embeddings[i:i + batch_size]
        collection.upsert(
            ids=[c["id"] for c in batch],
            embeddings=[e.tolist() for e in batch_embeddings],
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
        )
        logger.info(f"ChromaDB: upserted {min(i + batch_size, len(chunks))}/{len(chunks)}")

    logger.info(f"ChromaDB ingestion complete. Collection: {collection_name}")


def ingest_pinecone(chunks: List[Dict], embeddings, index_name: str = "bis-knowledge"):
    """Ingest into Pinecone."""
    try:
        from pinecone import Pinecone, ServerlessSpec
        import os
        import numpy as np
    except ImportError:
        logger.error("pinecone-client not installed: pip install pinecone-client")
        sys.exit(1)

    api_key = os.environ.get("PINECONE_API_KEY")
    if not api_key:
        logger.error("Set PINECONE_API_KEY environment variable")
        sys.exit(1)

    pc = Pinecone(api_key=api_key)
    dim = embeddings[0].shape[0]

    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    index = pc.Index(index_name)

    # Upsert in batches
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        batch_embeddings = embeddings[i:i + batch_size]
        vectors = [
            {
                "id": c["id"],
                "values": e.tolist(),
                "metadata": {**c["metadata"], "text": c["text"][:1000]},
            }
            for c, e in zip(batch, batch_embeddings)
        ]
        index.upsert(vectors=vectors)
        logger.info(f"Pinecone: upserted {min(i + batch_size, len(chunks))}/{len(chunks)}")

    logger.info(f"Pinecone ingestion complete. Index: {index_name}")


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Ingest BIS chunks into vector DB")
    parser.add_argument("--db", choices=["faiss", "chroma", "pinecone"], default="faiss")
    parser.add_argument("--chunks", default="output/vector_chunks.jsonl")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2",
                        help="Sentence-transformers model name")
    parser.add_argument("--index", default="bis-knowledge", help="Index/collection name")
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    if not chunks:
        logger.error("No chunks found. Run the crawler first.")
        sys.exit(1)

    model = get_embedder(args.model)
    embeddings = embed_chunks(chunks, model)

    if args.db == "faiss":
        ingest_faiss(chunks, embeddings)
    elif args.db == "chroma":
        ingest_chroma(chunks, embeddings, collection_name=args.index)
    elif args.db == "pinecone":
        ingest_pinecone(chunks, embeddings, index_name=args.index)

    logger.info("Ingestion complete.")


if __name__ == "__main__":
    main()
