"""
Wraps FAISS so the rest of the app doesn't need to know embedding/index
details. Went with FAISS over something like Pinecone/Weaviate because
this is meant to run locally with zero infra - no server, no signup,
just a folder on disk. Easy to swap out later if this needed to scale.
"""

import os
import pickle

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

import config

_embeddings = None


def get_embeddings():
    """Lazy-load the embedding model so it's only downloaded/loaded once
    per session instead of on every import."""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    return _embeddings


def build_vector_store(chunks):
    """Embed all chunks and build a fresh in-memory FAISS index."""
    embeddings = get_embeddings()
    store = FAISS.from_documents(chunks, embeddings)
    return store


def save_vector_store(store, session_id: str):
    """Persist the index to disk so a session can be reloaded without
    re-embedding everything (embedding is the slow part)."""
    path = os.path.join(config.VECTOR_STORE_DIR, session_id)
    store.save_local(path)
    return path


def load_vector_store(session_id: str):
    path = os.path.join(config.VECTOR_STORE_DIR, session_id)
    if not os.path.exists(path):
        return None
    embeddings = get_embeddings()
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)


def get_retriever(store, k=None):
    """Return a retriever configured with our default top-k setting.
    MMR (max marginal relevance) instead of plain similarity search so we
    don't get 5 near-duplicate chunks back for a broad query."""
    return store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k or config.TOP_K_CHUNKS, "fetch_k": 20},
    )
