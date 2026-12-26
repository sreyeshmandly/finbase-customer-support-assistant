from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import FRONTEND_URL
from app.routes.chat import router as chat_router

app = FastAPI(
    title="FinBase AI Customer Support Assistant",
    description="Grounded financial customer support using Retrieval-Augmented Generation.",
    version="1.0.0"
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
