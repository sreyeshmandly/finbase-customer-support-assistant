from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import FRONTEND_URL
from app.routes.chat import router as chat_router
from app.services.document_loader import load_pdf
from app.services.chunking import create_chunks
from app.services.retriever import (
    get_collection,
    reset_collection,
    store_chunks,
    collection_needs_rebuild,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    collection = get_collection()

    if collection_needs_rebuild(collection):
        print(
            "[FinBase] Embedding model changed. "
            "Rebuilding the vector collection."
        )

        pages = load_pdf()
        chunks = create_chunks(pages)

        reset_collection()
        stored_count = store_chunks(chunks)

        print(
            f"[FinBase] Re-ingestion completed. "
            f"Stored chunks: {stored_count}"
        )

    elif collection.count() == 0:
        print("[FinBase] Empty vector store. Starting knowledge-base ingestion.")

        pages = load_pdf()
        chunks = create_chunks(pages)

        stored_count = store_chunks(chunks)

        print(
            f"[FinBase] Ingestion completed. Stored chunks: {stored_count}"
        )

    else:
        print(
            f"[FinBase] Existing knowledge base loaded: "
            f"{collection.count()} chunks."
        )

    yield


app = FastAPI(
    title="FinBase AI Customer Support Assistant",
    description="Grounded financial customer support using Retrieval-Augmented Generation.",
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

app.include_router(chat_router, prefix="/api", tags=["Customer Support"])


@app.get("/")
def root():
    return {
        "status": "ok",
        "service": "FinBase AI Customer Support Assistant"
    }


@app.get("/api/health")
def health():
    return {"status": "ok"}
