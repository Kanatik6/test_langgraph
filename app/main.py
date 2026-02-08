import json
import logging

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

from app.graph import ask_question
from app.indexer import index_documents, list_indexed_documents

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

app = FastAPI(
    title="KG Legislation RAG API",
    description="RAG-система для поиска по законодательству Кыргызской Республики",
    version="1.0.0",
)


class AskRequest(BaseModel):
    query: str


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[dict]


class IndexResponse(BaseModel):
    status: str
    documents_count: int = 0
    chunks_count: int = 0
    message: str = ""


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/index", response_model=IndexResponse)
def run_indexing():
    """Scrape, download, and index all legislation documents."""
    try:
        result = index_documents()
        return IndexResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask")
def ask(request: AskRequest):
    """Ask a question about KG legislation."""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        result = ask_question(request.query)
        return Response(
            content=json.dumps(result, ensure_ascii=False),
            media_type="application/json",
        )
    except Exception as e:
        err_msg = str(e).lower()
        if "does not exist" in err_msg and "collection" in err_msg:
            raise HTTPException(
                status_code=400,
                detail="Коллекция не найдена. Сначала запустите индексацию: POST /index",
            )
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents")
def get_documents():
    """List all indexed documents."""
    try:
        docs = list_indexed_documents()
        return Response(
            content=json.dumps({"documents": docs, "count": len(docs)}, ensure_ascii=False),
            media_type="application/json",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
