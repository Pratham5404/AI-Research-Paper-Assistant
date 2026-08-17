"""
Central config for the app. Pulling all the knobs into one place so I'm
not hunting through 5 files every time I want to tweak chunk size or swap
the embedding model.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- API keys ---
# Groq gives a generous free tier and is *fast* - runs on their custom LPU
# hardware, so responses come back noticeably quicker than typical cloud LLMs.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
VECTOR_STORE_DIR = os.path.join(BASE_DIR, "vector_stores")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

# --- Chunking ---
# 1000/150 is a decent default for academic PDFs - big enough to keep a
# full idea/paragraph together, small enough that retrieval stays precise.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# --- Embeddings ---
# Local, free, no API calls needed. Runs fine on CPU for a handful of papers.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --- LLM ---
# llama-3.3-70b-versatile is a strong all-rounder on Groq's free tier -
# good reasoning quality and very fast inference. Swap to "llama-3.1-8b-instant"
# if you want even faster/cheaper responses at a slight quality tradeoff.
LLM_MODEL = "llama-3.3-70b-versatile"
LLM_TEMPERATURE = 0.2       # keep it factual, low creativity for grounded answers

# --- Retrieval ---
TOP_K_CHUNKS = 5            # how many chunks to pull per query
