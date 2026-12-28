import threading
import traceback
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
from app.services.ingestion_state import (
    update_ingestion_state,
    get_ingestion_state,
)


def ingest_knowledge_base():
    try:
        update_ingestion_state(
            status="initializing",
            error=None
        )

        print("[FinBase] Background knowledge base initialization started.")

        collection = get_collection()

        needs_rebuild = collection_needs_rebuild(collection)

        if needs_rebuild:
            print(
                "[FinBase] Embedding configuration changed. "
                "Rebuilding vector collection."
            )
            collection = reset_collection()

        existing_count = collection.count()

        update_ingestion_state(
            status="initializing",
            indexed_chunks=existing_count
        )

        metadata = collection.metadata or {}
        ingestion_complete = (
            metadata.get("ingestion_status") == "complete"
        )

        if ingestion_complete and existing_count > 0:
            print(
                f"[FinBase] Existing completed knowledge base loaded: "
                f"{existing_count} chunks."
            )

            update_ingestion_state(
                status="ready",
                indexed_chunks=existing_count
            )
            return

        print(
            f"[FinBase] Knowledge base ingestion incomplete. "
            f"Existing chunks: {existing_count}. Resuming ingestion."
        )

        pages = iter_pdf_pages()
        chunks = iter_chunks(pages)

        stored_count = store_chunks(chunks)

        print(
            f"[FinBase] Knowledge base ready. "
            f"Stored chunks: {stored_count}."
        )

        update_ingestion_state(
            status="ready",
            indexed_chunks=stored_count
        )

    except Exception as exc:
        print("[FinBase] Knowledge base initialization failed.")
        traceback.print_exc()

        try:
            collection = get_collection()
            indexed_chunks = collection.count()
        except Exception:
            indexed_chunks = 0

        update_ingestion_state(
            status="failed",
            indexed_chunks=indexed_chunks,
            error=type(exc).__name__
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[FinBase] Starting API server.")

    ingestion_thread = threading.Thread(
        target=ingest_knowledge_base,
        name="finbase-ingestion",
        daemon=True
    )

    ingestion_thread.start()

    yield

    print("[FinBase] API server shutting down.")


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
    state = get_ingestion_state()

    return {
        "status": "ok",
        "service": "FinBase AI Customer Support Assistant",
        "knowledge_base_status": state["status"]
    }


@app.get("/api/health")
def health():
    state = get_ingestion_state()

    return {
        "status": (
            "ok" if state["status"] == "ready"
            else state["status"]
        ),
        "knowledge_base_ready": state["status"] == "ready",
        "indexed_chunks": state["indexed_chunks"],
        "error": state["error"]
    }
