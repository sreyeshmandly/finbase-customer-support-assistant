# FinBase AI Customer Support Assistant

An AI-powered financial customer support application using Python, FastAPI, RAG, Google Gemini, ChromaDB, Sentence Transformers, and React.

## Features

- PDF ingestion using PyMuPDF.
- Six financial knowledge documents.
- Section-aware text chunking.
- Sentence Transformer embeddings.
- Persistent ChromaDB storage.
- Semantic document retrieval.
- Gemini-powered grounded responses.
- Source citations with document title, code, section, and page.
- Unsupported question handling.
- Follow-up question support.
- React customer support interface.
- Evaluation dataset and retrieval metrics.

## Technology Stack

Backend: Python, FastAPI, PyMuPDF, LangChain, Sentence Transformers, ChromaDB, Google Gemini.

Frontend: React, Vite, JavaScript, CSS.

## Architecture

### Document Ingestion

Merged PDF -> PyMuPDF -> Text Extraction -> Cleaning -> Section-Aware Chunking -> Sentence Transformers -> Embeddings -> Persistent ChromaDB.

### Customer Query

Customer -> React -> FastAPI -> Query Embedding -> ChromaDB Retrieval -> Relevant Context -> Gemini -> Grounded Answer -> Source Citations.

## Knowledge Base

The application uses sample_1_merged.pdf, containing six documents:

1. Fixed Deposits & Wealth Products.
2. Payments, UPI & Refund Settlement.
3. Credit Cards.
4. Savings Accounts & Banking Operations.
5. Personal Loans.
6. KYC, Compliance & Security.

Total merged PDF pages: 152.

## Local Setup

### Backend

    cd backend
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt

Configure the Gemini API key in backend/.env using backend/.env.example as a template.

Place sample_1_merged.pdf inside backend/data/.

Run ingestion:

    python ingest.py

Start the backend:

    python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

Backend URL: http://127.0.0.1:8000

API documentation: http://127.0.0.1:8000/docs

### Frontend

Open another terminal:

    cd frontend
    npm install
    npm run dev

Frontend URL: http://localhost:5173

## API

POST /api/chat

Example request:

    {
      "question": "What is the penalty for premature withdrawal of a fixed deposit?",
      "conversation_id": "fd-test-001"
    }

The response includes the generated answer, source citations, document codes, sections, page numbers, and grounding status.

## Evaluation

The evaluation dataset covers all six financial topics and unsupported questions.

Metrics include:

- Retrieval Top-1 accuracy.
- Recall@5.
- Mean Reciprocal Rank.
- Groundedness classification accuracy.
- Citation accuracy.
- Keyword coverage.

Run:

    python evaluate.py

## Security

- Keep Gemini API credentials in backend/.env.
- Never expose API keys in React.
- Exclude .env files from Git.
- Do not commit virtual environments or generated vector databases.

## Author

Developed as part of the ARTH Python Full Stack Developer assignment.
