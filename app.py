"""
app.py — FastAPI backend for BIS RAG frontend with conversation memory
Run with:
    uvicorn app:app --reload --port 8000
"""

import logging
import os
import pickle
import uuid
from pathlib import Path
from typing import List, Optional, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ── logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("bis_rag.server")

# ── load .env ─────────────────────────────────────────────────────────────────
def load_env():
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ[key.strip()] = val.strip()   # always overwrite

load_env()

# ── FastAPI ───────────────────────────────────────────────────────────────────
app = FastAPI(title="BIS Knowledge Base", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

frontend_dir = Path("frontend")
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory="frontend"), name="static")

# ── In-memory session store: session_id → list of {role, content} ─────────────
SESSIONS: Dict[str, List[Dict]] = {}
MAX_SESSION_TURNS = 20


# ── Schemas ───────────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str
    top_k: int = 6
    session_id: Optional[str] = None


class Source(BaseModel):
    rank: int
    score: float
    source_url: str
    document_title: str
    section_heading: str
    page_num: Optional[int]
    content_type: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[Source]
    session_id: str


# ── Lazy singletons ───────────────────────────────────────────────────────────
_retriever = None
_llm = None


def get_retriever():
    global _retriever
    if _retriever is None:
        from rag.ask import FAISSRetriever
        _retriever = FAISSRetriever()
    return _retriever


def get_llm():
    global _llm
    if _llm is None:
        from rag.ask import GroqLLM
        _llm = GroqLLM()
    return _llm


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    index = Path("frontend/index.html")
    if index.exists():
        return FileResponse(str(index))
    return {"status": "BIS RAG API running"}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ask", response_model=QueryResponse)
async def ask(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        retriever = get_retriever()
        llm       = get_llm()
    except SystemExit:
        raise HTTPException(
            status_code=503,
            detail="FAISS index or Groq API key not available. "
                   "Run the crawler and set GROQ_API_KEY."
        )

    # ── Get or create session ─────────────────────────────────────────────────
    session_id = req.session_id or str(uuid.uuid4())
    if session_id not in SESSIONS:
        SESSIONS[session_id] = []
    history = SESSIONS[session_id]

    try:
        # Retrieve fresh context chunks for this question
        chunks = retriever.retrieve(req.question, top_k=req.top_k)
        new_context = llm.build_context(chunks) if chunks else ""

        # Compose user message — inject fresh context + reference conversation
        if new_context:
            user_content = (
                f"NEW CONTEXT FROM BIS DOCUMENTS (for this question):\n\n"
                f"{new_context}\n\n"
                f"QUESTION: {req.question}\n\n"
                "Answer using the context above AND any relevant information "
                "from our previous conversation. "
                "Cite source URLs for every fact. "
                "If context is insufficient, say so clearly."
            )
        else:
            user_content = (
                f"QUESTION: {req.question}\n\n"
                "Answer based on our previous conversation only. "
                "If the answer is not covered, say so clearly."
            )

        history.append({"role": "user", "content": user_content})

        # Call Groq with full conversation history
        answer = llm.ask_with_history(history)

        history.append({"role": "assistant", "content": answer})

        # Trim oldest turns to avoid token overflow
        if len(history) > MAX_SESSION_TURNS * 2:
            history[:] = history[-(MAX_SESSION_TURNS * 2):]

        SESSIONS[session_id] = history

    except Exception as e:
        logger.error(f"RAG error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    sources = []
    seen = set()
    for i, c in enumerate(chunks, 1):
        url = c["metadata"].get("source_url", "")
        if url in seen:
            continue
        seen.add(url)
        sources.append(Source(
            rank=i,
            score=round(c["score"], 4),
            source_url=url,
            document_title=c["metadata"].get("document_title", ""),
            section_heading=c["metadata"].get("section_heading", ""),
            page_num=c["metadata"].get("page_num"),
            content_type=c["metadata"].get("content_type", ""),
        ))

    return QueryResponse(
        question=req.question,
        answer=answer,
        sources=sources,
        session_id=session_id,
    )


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    """Clear conversation history — called by New Chat button."""
    if session_id in SESSIONS:
        del SESSIONS[session_id]
    return {"cleared": True, "session_id": session_id}


@app.get("/stats")
async def stats():
    meta_path = Path("output/faiss_index/chunks_meta.pkl")
    if not meta_path.exists():
        return {"indexed": False}
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return {
        "indexed": True,
        "total_chunks": len(meta.get("ids", [])),
        "active_sessions": len(SESSIONS),
    }