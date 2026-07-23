"""
config.py
Central configuration for the HAWC AI Chemistry Tutor.
All values can be overridden via environment variables or a .env file
placed next to this file.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- LLM (Grok) ---
GROK_API_KEY: str = os.getenv("GROK_API_KEY", "")
GROK_MODEL: str = os.getenv("GROK_MODEL", "grok-2-latest")
GROK_API_URL: str = os.getenv("GROK_API_URL", "https://api.x.ai/v1/chat/completions")

# --- Embeddings ---
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")

# --- ChromaDB ---
CHROMA_PATH: str = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "chemistry_docs")

# --- Data ---
DATA_DIR: str = os.getenv("DATA_DIR", "./data")

# --- Chunking (token counts approximated by whitespace word count) ---
MAX_CHUNK_TOKENS: int = int(os.getenv("MAX_CHUNK_TOKENS", "500"))
CHUNK_OVERLAP_TOKENS: int = int(os.getenv("CHUNK_OVERLAP_TOKENS", "100"))

# --- Retrieval ---
TOP_K: int = int(os.getenv("TOP_K", "5"))

# --- Backend URL (used by the Streamlit frontend) ---
BACKEND_URL: str = os.getenv("BACKEND_URL", "http://localhost:8001")

# --- Conversation Memory ---
MEMORY_SIZE: int = int(os.getenv("MEMORY_SIZE", "5"))
