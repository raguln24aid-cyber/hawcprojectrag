"""
preprocess.py
Reads PDF files from the data directory, extracts text and tables, cleans it,
and chunks it for RAG using header-based, paragraph, and table chunking,
with token-based overlap splitting.
"""

import os
import re
import uuid
from typing import List, Dict

import fitz  # PyMuPDF

from config import DATA_DIR, MAX_CHUNK_TOKENS, CHUNK_OVERLAP_TOKENS

# ---------------------------------------------------------------------------
# Text & Table Extraction
# ---------------------------------------------------------------------------

def extract_pdf_content(filepath: str) -> List[Dict]:
    """Extract text and tables from a PDF file."""
    pages = []
    doc = fitz.open(filepath)
    for i, page in enumerate(doc, start=1):
        # Extract normal text
        text = page.get_text("text")
        
        # Extract tables
        tables = []
        if hasattr(page, "find_tables"):
            table_finder = page.find_tables()
            for table in table_finder:
                extracted_table = table.extract()
                if extracted_table:
                    # Basic Markdown table format representation
                    table_str = "\n".join([" | ".join([str(cell) if cell else "" for cell in row]) for row in extracted_table])
                    tables.append(table_str)
                    
        pages.append({"page": i, "text": text, "tables": tables})
    doc.close()
    return pages

# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

_PAGE_NUM_RE = re.compile(r"^\s*(page\s*)?\d{1,4}\s*$", re.IGNORECASE)
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_COPYRIGHT_RE = re.compile(r"^.*(copyright|©|\ball rights reserved\b).*$", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_BLANKLINE_RE = re.compile(r"\n{3,}")

def clean_text(raw: str) -> str:
    """Clean extracted text by removing page numbers, headers/footers, etc."""
    lines = raw.split("\n")
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        if _PAGE_NUM_RE.match(stripped) or _COPYRIGHT_RE.match(stripped):
            continue
        stripped = _URL_RE.sub("", stripped)
        cleaned_lines.append(stripped)

    text = "\n".join(cleaned_lines)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_BLANKLINE_RE.sub("\n\n", text)
    return text.strip()

# ---------------------------------------------------------------------------
# Heading Detection
# ---------------------------------------------------------------------------

def _is_heading(line: str) -> bool:
    """Heuristic heading detector."""
    line = line.strip()
    if not line or len(line) > 80 or line.endswith((".", ",", ";")):
        return False
    word_count = len(line.split())
    if word_count > 10 or (word_count == 1 and len(line) <= 3):
        return False
    if line.isupper() or re.match(r"^\d+(\.\d+)*[\.\)]?\s+\S", line):
        return True
    words = line.split()
    capitalized = sum(1 for w in words if w[:1].isupper())
    return bool(words and capitalized / len(words) >= 0.7)

# ---------------------------------------------------------------------------
# Sectioning
# ---------------------------------------------------------------------------

def _sectionize(text: str) -> List[Dict]:
    """Split text into (header, paragraph_text) blocks."""
    blocks: List[Dict] = []
    current_header = "General"
    paragraph_buf: List[str] = []

    def flush():
        nonlocal paragraph_buf
        if paragraph_buf:
            para_text = " ".join(paragraph_buf).strip()
            if para_text:
                blocks.append({"header": current_header, "text": para_text})
            paragraph_buf = []

    raw_paragraphs = re.split(r"\n\s*\n", text)
    for para in raw_paragraphs:
        para_lines = [l for l in para.split("\n") if l.strip()]
        for line in para_lines:
            if _is_heading(line):
                flush()
                current_header = line.strip()
            else:
                paragraph_buf.append(line.strip())
        flush()
    return blocks

# ---------------------------------------------------------------------------
# Token-based splitting
# ---------------------------------------------------------------------------

def _split_large_text(text: str, max_tokens: int, overlap_tokens: int) -> List[str]:
    """Split text longer than max_tokens into overlapping chunks."""
    words = text.split()
    if len(words) <= max_tokens:
        return [text]
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_tokens, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap_tokens
    return chunks

# ---------------------------------------------------------------------------
# Main chunking entry points
# ---------------------------------------------------------------------------

def chunk_document(filepath: str, filename: str) -> List[Dict]:
    """Extract, clean and chunk a single PDF file."""
    if not filename.lower().endswith(".pdf"):
        return []

    pages = extract_pdf_content(filepath)
    chunks = []

    for page_info in pages:
        page_num = page_info["page"]
        
        # Process regular text
        cleaned = clean_text(page_info["text"])
        if cleaned:
            blocks = _sectionize(cleaned)
            for block in blocks:
                sub_texts = _split_large_text(block["text"], MAX_CHUNK_TOKENS, CHUNK_OVERLAP_TOKENS)
                for sub_text in sub_texts:
                    if len(sub_text.split()) >= 5:
                        chunks.append({
                            "chunk_id": str(uuid.uuid4()),
                            "document": filename,
                            "page": page_num,
                            "header": block["header"],
                            "text": sub_text,
                        })
        
        # Process tables
        for idx, table_text in enumerate(page_info["tables"], start=1):
            if table_text.strip():
                sub_texts = _split_large_text(table_text, MAX_CHUNK_TOKENS, CHUNK_OVERLAP_TOKENS)
                for sub_text in sub_texts:
                    chunks.append({
                        "chunk_id": str(uuid.uuid4()),
                        "document": filename,
                        "page": page_num,
                        "header": f"Table {idx}",
                        "text": sub_text,
                    })

    return chunks

def chunk_all_documents() -> List[Dict]:
    """Walk the data directory and chunk every PDF file found."""
    all_chunks: List[Dict] = []
    if not os.path.isdir(DATA_DIR):
        return all_chunks
    for filename in sorted(os.listdir(DATA_DIR)):
        filepath = os.path.join(DATA_DIR, filename)
        if os.path.isfile(filepath) and filename.lower().endswith(".pdf"):
            all_chunks.extend(chunk_document(filepath, filename))
    return all_chunks
