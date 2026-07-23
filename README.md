# HAWC AI Chemistry Tutor

A production-ready RAG (Retrieval-Augmented Generation) application designed specifically for chemistry education. It ingests PDF documents, processes them into semantically meaningful chunks, and uses advanced vector search combined with the Grok LLM to provide highly accurate, grounded answers to user questions.

## 🏗 Architecture

The system is built with modularity and scalability in mind:

- **Frontend:** Streamlit - Provides a user-friendly conversational interface with chat history, source highlighting, and related topics.
- **Backend:** FastAPI - A fast, asynchronous Python web framework that orchestrates the RAG pipeline.
- **Vector Database:** ChromaDB - Stores embedded document chunks locally for efficient cosine-similarity retrieval.
- **Embeddings Model:** `BAAI/bge-base-en-v1.5` (via `sentence-transformers`) - Converts text chunks into high-dimensional vectors.
- **LLM Engine:** xAI Grok API (`grok-2-latest`) - Generates grounded answers based strictly on retrieved context.
- **PDF Processing:** PyMuPDF (`fitz`) - Extracts text and identifies tables efficiently.

##Architexture Diagram

<img width="1536" height="1024" alt="ChatGPT Image Jul 23, 2026, 01_04_46 PM" src="https://github.com/user-attachments/assets/abd66b1a-bf51-45d0-ba0e-da7db4b3341c" />


### Pipeline Overview
1. **Ingestion:** PDF → Text/Table Extraction → Text Cleaning → Header/Paragraph/Table Chunking → Token Splitting (500 tokens, 100 overlap) → BGE Embeddings → ChromaDB.
2. **Retrieval:** User Question → BGE Embedding → ChromaDB Vector Search (Top-K) → Context Generation.
3. **Generation:** Context + Chat History + Question → Grok LLM → Answer + Exact Source Highlighting + 3-5 Related Topics.

## 🚀 Setup Instructions

### Prerequisites
- Docker & Docker Compose (Recommended)
- OR Python 3.11+ (For local setup)
- xAI Grok API Key

### 1. Environment Configuration
Create a `.env` file in the root directory (alongside `docker-compose.yml`):
```env
GROK_API_KEY=your_xai_api_key_here
GROK_MODEL=grok-2-latest
MAX_CHUNK_TOKENS=500
CHUNK_OVERLAP_TOKENS=100
MEMORY_SIZE=5
```

### 2. Add Documents
Place your chemistry PDF files into the `data/` directory.

### 3. Run via Docker (Recommended)
This will build and start both the FastAPI backend and Streamlit frontend.
```bash
docker compose up --build
```
- **Frontend:** http://localhost:8501
- **Backend API:** http://localhost:8000

### 4. Run Locally (Without Docker)
1. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the Backend:
   ```bash
   uvicorn app:app --host 0.0.0.0 --port 8001
   ```
4. Start the Frontend (in a new terminal):
   ```bash
   streamlit run streamlit_app.py --server.port 8501
   ```

## 🧠 Assumptions

- **PDF Only:** The application only processes `.pdf` files. Other formats are ignored.
- **Chemistry Focus:** The LLM's system prompt is tailored for a Chemistry Tutor persona.
- **Local Embeddings:** The BGE embedding model runs locally and requires sufficient CPU/RAM resources to load initially.
- **In-Memory History:** Chat history for memory is stored in-memory on the backend. Restarting the backend clears active sessions.

## 📚 API Documentation

For detailed backend API usage, endpoints, and schemas, please refer to [API_DOCS.md](./API_DOCS.md).

## 🔮 Future Improvements

1. **Persistent Memory Database:** Transition conversation memory from in-memory (`Dict`) to a database (e.g., PostgreSQL or Redis) to maintain chat history across server restarts.
2. **Advanced Multi-Modal RAG:** Support extracting and understanding images, molecular diagrams, and complex mathematical formulas directly from PDFs using Vision LLMs.
3. **Re-ranking:** Implement a cross-encoder re-ranker (e.g., `bge-reranker`) after the initial ChromaDB vector retrieval to significantly improve context accuracy.
4. **Streaming Responses:** Implement Server-Sent Events (SSE) in FastAPI and Streamlit to stream the LLM response word-by-word for a better user experience.
5. **Authentication:** Add user authentication to support multi-tenant usage securely over the web.
6. **Complex Table Parsing:** Use specialized OCR/Table layout models for dense data tables that standard text extraction misses.

##Screen Shot

USER INTERFACE:

<img width="1917" height="970" alt="Screenshot 2026-07-23 131933" src="https://github.com/user-attachments/assets/669b5ef7-bb29-4624-ac2a-0906cdc6dbe1" />

INGESTING PDF:

<img width="1918" height="971" alt="Screenshot 2026-07-23 131946" src="https://github.com/user-attachments/assets/9c1fddef-872f-4cb9-9ff1-6310dd4332dc" />

READY TO CHAT:

<img width="1918" height="971" alt="Screenshot 2026-07-23 140107" src="https://github.com/user-attachments/assets/4b253358-09d5-4edb-843c-c5c76a98ad0f" />

QUERY WITH IN KNOWLEDGE:

<img width="1918" height="977" alt="Screenshot 2026-07-23 140308" src="https://github.com/user-attachments/assets/f5334bfc-fd7f-4eae-b7a3-bc8e5ac11f5d" />

QUERY NOT IN KNOWLEDGE:

<img width="1918" height="970" alt="Screenshot 2026-07-23 140400" src="https://github.com/user-attachments/assets/e03b0a49-2014-4be3-bbb4-6bb0de790036" />




