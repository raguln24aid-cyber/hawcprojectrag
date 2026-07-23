# HAWC AI Chemistry Tutor - API Documentation

The backend is built with FastAPI and runs on port `8001` by default. It provides Swagger UI documentation automatically at `http://localhost:8001/docs`.

Below is the detailed specification of the REST API endpoints.

---

## 1. Health Check
Checks if the backend server is running.

- **URL:** `/`
- **Method:** `GET`
- **Response:**
  ```json
  {
      "status": "Backend Running"
  }
  ```

---

## 2. Ingest Documents
Reads all PDF documents in the `data/` directory, extracts the text and tables, chunks them, generates embeddings, and stores them in ChromaDB. **Note:** This endpoint resets the existing Chroma collection to prevent duplicates.

- **URL:** `/ingest`
- **Method:** `POST`
- **Response (Success 200):**
  ```json
  {
      "status": "success",
      "chunks_stored": 145
  }
  ```
- **Response (Error 404 - No Documents Found):**
  ```json
  {
      "detail": "No PDF documents found in the data directory."
  }
  ```
- **Response (Error 500):**
  ```json
  {
      "detail": "Ingestion failed: <error_message>"
  }
  ```

---

## 3. Ask Question
Processes a user question, retrieves relevant context from ChromaDB, utilizes the conversation history for context, and generates a grounded response along with source highlights and related topics.

- **URL:** `/ask`
- **Method:** `POST`
- **Request Body:**
  ```json
  {
      "session_id": "string (uuid recommended)",
      "question": "string"
  }
  ```
- **Response (Success 200):**
  ```json
  {
      "answer": "Hybridization is the concept of mixing atomic orbitals into new hybrid orbitals...",
      "sources": [
          {
              "document": "Chemistry_Notes.pdf",
              "page": 12,
              "header": "3.1 Hybridization",
              "text": "...this leads to the hybridization of carbon into sp3 orbitals...",
              "score": 0.8921
          }
      ],
      "related_topics": [
          "Molecular Orbital Theory",
          "VSEPR Theory",
          "Sigma and Pi Bonds"
      ]
  }
  ```
- **Response (Error 400 - Empty Question):**
  ```json
  {
      "detail": "Question must not be empty."
  }
  ```
- **Response (Error 500 - Missing API Key / External API Failure):**
  ```json
  {
      "detail": "GROK_API_KEY is not set. Please configure it in your .env file."
  }
  ```

---

## 4. Clear Memory
Clears the conversation history (context) for a specific user session.

- **URL:** `/clear_memory`
- **Method:** `POST`
- **Request Body:**
  ```json
  {
      "session_id": "string (uuid recommended)"
  }
  ```
- **Response (Success 200):**
  ```json
  {
      "status": "success",
      "message": "Memory cleared for session <session_id>"
  }
  ```
