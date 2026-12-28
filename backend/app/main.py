from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import FRONTEND_URL
from app.routes.chat import router as chat_router
from app.services.document_loader import iter_pdf_pages
from app.services.chunking import iter_chunks
from app.services.retriever import (
    get_collection,
    reset_collection,
    store_chunks,
    collection_needs_rebuild,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    collection = get_collection()

    needs_rebuild = collection_needs_rebuild(collection)

    if needs_rebuild:
        print(
            "[FinBase] Embedding configuration changed. "
            "Rebuilding vector collection."
        )
        collection = reset_collection()

    metadata = collection.metadata or {}
    ingestion_complete = (
        metadata.get("ingestion_status") == "complete"
    )

    if ingestion_complete:
        print(
            f"[FinBase] Existing completed knowledge base loaded: "
            f"{collection.count()} chunks."
        )
    else:
        print(
            f"[FinBase] Knowledge base ingestion incomplete. "
            f"Existing chunks: {collection.count()}. "
            f"Resuming ingestion."
        )

        pages = iter_pdf_pages()
        chunks = iter_chunks(pages)

        stored_count = store_chunks(chunks)

        print(
            f"[FinBase] Knowledge base ready. "
            f"Stored chunks: {stored_count}."
        )

    yield


app = FastAPI(
    title="FinBase AI Customer Support Assistant",
    description=(
        "Grounded financial customer support "
        "using Retrieval-Augmented Generation."
    ),
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL, "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

app.include_router(
    chat_router,
    prefix="/api",
    tags=["Customer Support"]
)


@app.get("/")
def root():
    return {
        "status": "ok",
        "service": "FinBase AI Customer Support Assistant"
    }


@app.get("/api/health")
def health():
    collection = get_collection()
    metadata = collection.metadata or {}

    ready = (
        metadata.get("ingestion_status") == "complete"
        and collection.count() > 0
    )

    return {
        "status": "ok" if ready else "initializing",
        "knowledge_base_ready": ready,
        "indexed_chunks": collection.count()
    }
