"""
vector_db.py — FinRL-X RAG Layer (ChromaDB)
============================================
Implements Contextual Memory for the LLM Analyst (Plan §2.3):
  • Stores ONLY bullet-point summaries (≤3 points) — not raw filings.
  • Summarization is performed by a fast local LLM call before storage.
  • query_context(ticker) retrieves top-k relevant past summaries for RAG.
  • Gracefully degrades if ChromaDB is unavailable.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "data" / "chromadb"
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

_LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
_API_KEY      = os.getenv("OPENROUTER_API_KEY", "")
_SUMMARIZER   = os.getenv("LLM_PRIMARY_MODEL", "meta-llama/llama-3.3-70b-instruct:free")


# ---------------------------------------------------------------------------
# Bullet-point summarizer (Plan §2.3 — "Top 3 Executive Bullet Points")
# ---------------------------------------------------------------------------

def _summarize_to_bullets(raw_text: str) -> str:
    """
    Sends raw filing / news text to a fast LLM and returns ≤3 bullet points.
    Falls back to first 500 chars if the LLM call fails.
    """
    try:
        from openai import OpenAI
        client = OpenAI(api_key=_API_KEY, base_url=_LLM_BASE_URL)
        resp = client.chat.completions.create(
            model=_SUMMARIZER,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a financial document summarizer. "
                        "Extract exactly 3 key executive bullet points from the text. "
                        "Each bullet must be ≤15 words. Output ONLY the 3 bullets, "
                        "each on a new line starting with '•'."
                    ),
                },
                {"role": "user", "content": raw_text[:4000]},
            ],
            temperature=0.0,
            max_tokens=200,
        )
        return resp.choices[0].message.content.strip()
    except Exception as exc:
        log.warning("Summarizer LLM failed (%s). Using truncated text.", exc)
        return raw_text[:500]


# ---------------------------------------------------------------------------
# VectorDB
# ---------------------------------------------------------------------------

class VectorDB:
    """
    Lightweight ChromaDB wrapper for per-ticker contextual memory.

    Usage:
        db = VectorDB()
        db.add_document("AAPL", "Apple Q4 2023 earnings call transcript...")
        ctx = db.query_context("AAPL", n_results=3)
    """

    COLLECTION_NAME = "finrlx_rag_memory"

    def __init__(self, persist_directory: Optional[Path] = None) -> None:
        self._dir = Path(persist_directory) if persist_directory else CHROMA_DIR
        self._client     = None
        self._collection = None
        self._init_chroma()

    def _init_chroma(self) -> None:
        try:
            import chromadb
            self._client = chromadb.PersistentClient(path=str(self._dir))
            self._collection = self._client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            log.info("ChromaDB initialized at %s (docs: %d)",
                     self._dir, self._collection.count())
        except ImportError:
            log.warning("chromadb not installed — VectorDB will be a no-op.")
        except Exception as exc:
            log.error("ChromaDB init failed: %s", exc)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_document(
        self,
        ticker:    str,
        raw_text:  str,
        doc_id:    Optional[str] = None,
        metadata:  Optional[dict] = None,
    ) -> str:
        """
        Summarizes raw_text to ≤3 bullet points and stores in ChromaDB.
        Returns the document ID.
        """
        import time
        time.sleep(1.0)  # Throttling to avoid OpenRouter 429 rate limits
        if self._collection is None:
            return ""

        bullets  = _summarize_to_bullets(raw_text)
        final_id = doc_id or f"{ticker}_{hash(raw_text) & 0xFFFFFFFF:08x}"
        meta     = {"ticker": ticker, **(metadata or {})}

        try:
            self._collection.upsert(
                ids=[final_id],
                documents=[bullets],
                metadatas=[meta],
            )
            log.info("Stored RAG doc %s for %s (%d chars)",
                     final_id, ticker, len(bullets))
        except Exception as exc:
            log.error("ChromaDB upsert failed: %s", exc)

        return final_id

    def query_context(self, ticker: str, n_results: int = 3) -> str:
        """
        Retrieves top-k summarized bullet points for a ticker, formatted as
        a single string for injection into the LLM prompt (Plan §2.3).
        """
        if self._collection is None:
            return "No historical context available."

        try:
            results = self._collection.query(
                query_texts=[ticker],
                n_results=min(n_results, self._collection.count()),
                where={"ticker": ticker},
            )
            docs = results.get("documents", [[]])[0]
            if not docs:
                return "No historical context available."
            return "\n---\n".join(docs)
        except Exception as exc:
            log.warning("ChromaDB query failed: %s", exc)
            return "No historical context available."

    def get_stats(self) -> dict:
        if self._collection is None:
            return {"status": "unavailable"}
        return {
            "status":     "ok",
            "doc_count":  self._collection.count(),
            "persist_dir": str(self._dir),
        }

    def clear(self, ticker: Optional[str] = None) -> None:
        """Remove all (or ticker-specific) documents from the collection."""
        if self._collection is None:
            return
        if ticker:
            docs = self._collection.get(where={"ticker": ticker})
            if docs["ids"]:
                self._collection.delete(ids=docs["ids"])
                log.info("Cleared %d docs for %s", len(docs["ids"]), ticker)
        else:
            self._client.delete_collection(self.COLLECTION_NAME)
            self._init_chroma()
            log.info("Cleared entire RAG collection.")


# ---------------------------------------------------------------------------
# CLI demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    db = VectorDB()
    _sample = (
        "Apple Inc. Q4 2023 Earnings Call. Tim Cook: iPhone 15 demand exceeds supply "
        "in all regions. Luca Maestri: Services revenue grew 16% YoY to $22.3B. "
        "Capital return program: $25B additional buyback authorized."
    )
    doc_id = db.add_document("AAPL", _sample)
    print(f"Stored: {doc_id}")
    ctx = db.query_context("AAPL")
    print(f"Context:\n{ctx}")
    print(db.get_stats())
