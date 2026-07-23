FROM python:3.11-slim

WORKDIR /app

# Install build tools if necessary (for chromadb and other C extensions)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Create directories for data and chromadb
RUN mkdir -p data chroma_db

EXPOSE 8001
EXPOSE 8501

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]
