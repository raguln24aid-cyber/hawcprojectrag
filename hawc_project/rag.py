"""
rag.py
Core RAG logic: embedding generation, ChromaDB storage/retrieval, and
grounded answer generation via the Grok API.
"""

import json
from typing import List, Dict, Optional, Any

import chromadb
import requests
from sentence_transformers import SentenceTransformer

import config
from preprocess import chunk_all_documents

# ---------------------------------------------------------------------------
# Lazy singletons (loaded once per process, reused across requests)
# ---------------------------------------------------------------------------

_embedder: Optional[SentenceTransformer] = None
_chroma_client = None
_collection = None


def get_embedder() -> SentenceTransformer:
    """Load the BGE embedding model once and cache it in memory."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(config.EMBEDDING_MODEL)
    return _embedder


def get_collection():
    """Get (or create) the persistent Chroma collection."""
    global _chroma_client, _collection
    if _collection is None:
        _chroma_client = chromadb.PersistentClient(path=config.CHROMA_PATH)
        _collection = _chroma_client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a list of texts using the BGE model."""
    model = get_embedder()
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return embeddings.tolist()

# ---------------------------------------------------------------------------
# Conversation Memory Component
# ---------------------------------------------------------------------------

class ConversationMemory:
    """Maintains chat history by session ID."""
    def __init__(self, memory_size: int = config.MEMORY_SIZE):
        self.memory_size = memory_size
        self.sessions: Dict[str, List[Dict[str, str]]] = {}

    def add_message(self, session_id: str, role: str, content: str):
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        self.sessions[session_id].append({"role": role, "content": content})
        # keep last N messages based on memory_size (each pair is 2 messages, so 2 * memory_size)
        if len(self.sessions[session_id]) > self.memory_size * 2:
            self.sessions[session_id] = self.sessions[session_id][-(self.memory_size * 2):]

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        return self.sessions.get(session_id, [])

    def clear(self, session_id: str):
        if session_id in self.sessions:
            del self.sessions[session_id]

# Singleton memory
_memory = ConversationMemory()

def clear_session_memory(session_id: str):
    _memory.clear(session_id)

# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

def ingest_documents() -> int:
    """Chunk every document in the data directory, embed and store."""
    chunks = chunk_all_documents()
    if not chunks:
        raise FileNotFoundError("No PDF documents found in the data directory.")

    collection = get_collection()

    existing_ids = collection.get()["ids"]
    if existing_ids:
        collection.delete(ids=existing_ids)

    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    ids = [c["chunk_id"] for c in chunks]
    metadatas = [
        {"document": c["document"], "page": c["page"], "header": c["header"]}
        for c in chunks
    ]

    collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    return len(chunks)


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def retrieve(question: str, top_k: Optional[int] = None) -> List[Dict]:
    """Retrieve top_k most similar chunks."""
    top_k = top_k or config.TOP_K
    collection = get_collection()

    if collection.count() == 0:
        raise ValueError("The knowledge base is empty. Run /ingest first.")

    query_embedding = embed_texts([f"query: {question}"])[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    if results["documents"]:
        for text, meta, distance in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            similarity = round(1 - distance, 4)
            retrieved.append({
                "text": text,
                "document": meta["document"],
                "page": meta["page"],
                "header": meta["header"],
                "score": similarity,
            })
        retrieved.sort(key=lambda r: r["score"], reverse=True)
    return retrieved

# ---------------------------------------------------------------------------
# Answer Generation
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an AI Chemistry Tutor.

Rules:
- Answer ONLY using the retrieved context provided below.
- Never hallucinate. Never answer from your own outside knowledge.
- If the context is insufficient to answer the question, respond exactly:
  "I could not find this information in the provided chemistry material."
- When you do answer, always mention the document name, page number, and header
  the information came from.
- Consider the conversation history if applicable.
"""

def _build_context(retrieved: List[Dict]) -> str:
    parts = []
    for i, r in enumerate(retrieved, start=1):
        parts.append(
            f"[Source {i}] Document: {r['document']} | Page: {r['page']} | "
            f"Header: {r['header']}\n{r['text']}"
        )
    return "\n\n".join(parts)


def generate_answer(question: str, retrieved: List[Dict], history: List[Dict[str, str]]) -> str:
    """Call the Grok API to generate an answer grounded in context."""
    if not config.GROK_API_KEY:
        raise EnvironmentError("GROK_API_KEY is not set. Please configure it in your .env file.")

    context = _build_context(retrieved)
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer using only the context above, and cite document/page/header."

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_prompt})

    payload = {
        "model": config.GROK_MODEL,
        "messages": messages,
        "temperature": 0.1,
    }
    headers = {
        "Authorization": f"Bearer {config.GROK_API_KEY}",
        "Content-Type": "application/json",
    }

    response = requests.post(config.GROK_API_URL, json=payload, headers=headers, timeout=60)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def generate_related_topics(context_text: str) -> List[str]:
    """Generate 3-5 related topics or follow-up questions based on the context."""
    if not config.GROK_API_KEY:
        return []
    
    prompt = f"Context:\n{context_text}\n\nBased on the above context, suggest 3 to 5 related topics or follow-up questions. Return ONLY a JSON list of strings, e.g. [\"Topic 1\", \"Topic 2\"]."
    
    payload = {
        "model": config.GROK_MODEL,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant that generates related topics. Output only a valid JSON array of strings."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.3,
    }
    headers = {
        "Authorization": f"Bearer {config.GROK_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(config.GROK_API_URL, json=payload, headers=headers, timeout=30)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip()
        # Clean up markdown if any
        if content.startswith("```json"):
            content = content[7:-3].strip()
        elif content.startswith("```"):
            content = content[3:-3].strip()
        topics = json.loads(content)
        if isinstance(topics, list):
            return topics[:5]
    except Exception:
        pass
    return []


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def ask(session_id: str, question: str) -> Dict[str, Any]:
    """Full RAG pipeline with memory."""
    if not question or not question.strip():
        raise ValueError("Question must not be empty.")

    history = _memory.get_history(session_id)
    retrieved = retrieve(question)

    if not retrieved or retrieved[0]["score"] < 0.3:
        ans = "I could not find this information in the provided chemistry material."
        _memory.add_message(session_id, "user", question)
        _memory.add_message(session_id, "assistant", ans)
        return {
            "answer": ans,
            "sources": [],
            "related_topics": []
        }

    answer = generate_answer(question, retrieved, history)
    
    # Generate related topics based on context
    context_text = _build_context(retrieved)
    related = generate_related_topics(context_text)

    # Save to memory
    _memory.add_message(session_id, "user", question)
    _memory.add_message(session_id, "assistant", answer)
    
    # Format sources for highlighting
    formatted_sources = []
    for r in retrieved:
        formatted_sources.append({
            "document": r["document"],
            "page": r["page"],
            "header": r["header"],
            "text": r["text"], # highlight exact paragraph
            "score": r["score"]
        })

    return {
        "answer": answer,
        "sources": formatted_sources,
        "related_topics": related
    }
