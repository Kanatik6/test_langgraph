import logging
import subprocess
import time
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from app.config import (
    CHROMA_HOST,
    CHROMA_PORT,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DATA_DIR,
)
from app.scraper import download_docs

logger = logging.getLogger(__name__)


def extract_text_from_doc(filepath: Path) -> str:
    """Extract text from a .doc or .docx file."""
    suffix = filepath.suffix.lower()

    if suffix == ".docx":
        from docx import Document

        doc = Document(str(filepath))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    # For .doc files, use antiword
    try:
        result = subprocess.run(
            ["antiword", str(filepath)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout
    except FileNotFoundError:
        logger.warning("antiword not found, trying python-docx as fallback")

    # Fallback: try python-docx anyway (works for some .doc files)
    try:
        from docx import Document

        doc = Document(str(filepath))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except Exception as e:
        logger.error("Cannot extract text from %s: %s", filepath.name, e)
        return ""


def get_chroma_client() -> chromadb.HttpClient:
    return chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)


_embed_model = None


def get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    return _embed_model


def index_documents() -> dict:
    """Download, parse, chunk, and index all legislation documents."""
    # Step 1: Download documents
    docs_info = download_docs()
    if not docs_info:
        return {"status": "error", "message": "No documents downloaded"}

    # Step 2: Extract text from documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks = []
    all_metadatas = []
    all_ids = []

    for doc_info in docs_info:
        filepath = Path(doc_info["path"])
        text = extract_text_from_doc(filepath)

        if not text:
            logger.warning("Empty text for %s, skipping", filepath.name)
            continue

        chunks = splitter.split_text(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metadatas.append({
                "source": doc_info["filename"],
                "title": doc_info["title"],
                "url": doc_info["url"],
                "chunk_index": i,
            })
            all_ids.append(f"{filepath.stem}_chunk_{i}")

    if not all_chunks:
        return {"status": "error", "message": "No text extracted from documents"}

    logger.info("Created %d chunks from %d documents", len(all_chunks), len(docs_info))

    # Step 3: Create embeddings and store in ChromaDB
    model = get_embed_model()
    client = get_chroma_client()

    # Delete existing collection if it exists
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Process in batches — local model, no rate limits
    batch_size = 100
    for start in range(0, len(all_chunks), batch_size):
        end = min(start + batch_size, len(all_chunks))
        batch_texts = all_chunks[start:end]
        batch_ids = all_ids[start:end]
        batch_metas = all_metadatas[start:end]

        batch_embeddings = model.encode(batch_texts).tolist()

        collection.add(
            ids=batch_ids,
            embeddings=batch_embeddings,
            documents=batch_texts,
            metadatas=batch_metas,
        )
        logger.info("Indexed batch %d-%d / %d", start, end, len(all_chunks))

    return {
        "status": "ok",
        "documents_count": len(docs_info),
        "chunks_count": len(all_chunks),
    }


def search_documents(query: str, top_k: int = 5) -> list[dict]:
    """Search for relevant chunks in ChromaDB."""
    model = get_embed_model()
    client = get_chroma_client()

    collection = client.get_collection(COLLECTION_NAME)
    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = []
    for i in range(len(results["ids"][0])):
        docs.append({
            "content": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "score": 1 - results["distances"][0][i],  # cosine similarity
        })

    return docs


def list_indexed_documents() -> list[dict]:
    """List all unique documents in the index."""
    client = get_chroma_client()
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        return []

    results = collection.get(include=["metadatas"])
    seen = set()
    documents = []
    for meta in results["metadatas"]:
        source = meta.get("source", "")
        if source not in seen:
            seen.add(source)
            documents.append({
                "filename": source,
                "title": meta.get("title", ""),
                "url": meta.get("url", ""),
            })

    return documents
