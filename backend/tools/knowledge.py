"""
Tool: knowledge_lookup
A small RAG tool over curated astrology reference notes.
Uses sentence-transformers for embeddings + ChromaDB as the vector store.
The knowledge base is seeded from data/astro_knowledge.jsonl on first run.
"""

from __future__ import annotations
import json
import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_DB_PATH = Path(__file__).parent.parent / "data" / "chroma_db"
_KNOWLEDGE_PATH = Path(__file__).parent.parent / "data" / "astro_knowledge.jsonl"
_COLLECTION_NAME = "astro_knowledge"

# Lazy globals — initialised on first call
_collection = None


def _get_collection():
    global _collection
    if _collection is not None:
        return _collection

    import chromadb
    from chromadb.utils import embedding_functions

    _DB_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(_DB_PATH))

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    existing = [c.name for c in client.list_collections()]
    if _COLLECTION_NAME in existing:
        _collection = client.get_collection(_COLLECTION_NAME, embedding_function=ef)
    else:
        _collection = client.create_collection(_COLLECTION_NAME, embedding_function=ef)
        _seed_knowledge(_collection)

    return _collection


def _seed_knowledge(collection):
    """Seed the vector store from the JSONL knowledge file."""
    if not _KNOWLEDGE_PATH.exists():
        logger.warning("Knowledge file not found: %s", _KNOWLEDGE_PATH)
        return

    docs, ids, metas = [], [], []
    with open(_KNOWLEDGE_PATH, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            docs.append(item["text"])
            ids.append(f"doc_{i}")
            metas.append({"topic": item.get("topic", ""), "tags": ",".join(item.get("tags", []))})

    if docs:
        # Batch upsert
        batch = 100
        for start in range(0, len(docs), batch):
            collection.upsert(
                documents=docs[start:start+batch],
                ids=ids[start:start+batch],
                metadatas=metas[start:start+batch],
            )
        logger.info("Seeded knowledge base with %d entries.", len(docs))


def knowledge_lookup(query: str, n_results: int = 4) -> dict:
    """
    Retrieve relevant astrology knowledge passages for a query.

    Args:
        query:     The question or topic to look up.
        n_results: Number of passages to return (default 4).

    Returns:
        {"passages": [{"text": str, "topic": str, "score": float}], "error": None}
    """
    if not query or not query.strip():
        return {"passages": [], "error": "Query is empty."}

    try:
        col = _get_collection()
        results = col.query(
            query_texts=[query.strip()],
            n_results=min(n_results, col.count() or 1),
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        return {"passages": [], "error": f"Knowledge lookup failed: {e}"}

    passages = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metas, dists):
        passages.append({
            "text": doc,
            "topic": meta.get("topic", ""),
            "score": round(1 - dist, 4),   # cosine similarity ≈ 1 - L2 distance (approx)
        })

    return {"passages": passages, "error": None}
