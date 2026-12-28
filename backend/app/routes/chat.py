import json
import re
import uuid
import time
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from app.config import TOP_K, MAX_DISTANCE, LOG_DIR
from app.schemas.chat_schema import ChatRequest, ChatResponse, SourceReference
from app.services.retriever import search_chunks
from app.services.llm_service import generate_answer
from app.services.ingestion_state import get_ingestion_state

router = APIRouter()
conversations = {}

ABSTENTION = (
    "I could not find sufficient information about this in the supplied "
    "FinBase knowledge base. Please contact FinBase customer support "
    "for confirmation."
)


def is_follow_up(question):
    text = question.lower().strip()
    words = text.split()

    if not text:
        return False

    starts_with_reference = re.match(
        r"^(what about|how about|and what about|"
        r"what if|how does that|what does that|"
        r"and if|within 7 days|within seven days|"
        r"after that|in that case)\b",
        text
    )

    if starts_with_reference:
        return True

    short_reference = (
        len(words) <= 10
        and re.search(
            r"\b(it|they|them|that|those|this|these|there|"
            r"same|such|instead)\b",
            text
        )
    )

    return bool(short_reference)


def log_query(question, matches, answer):
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "retrieved": [
            {
                "source": item["metadata"].get("source"),
                "document": item["metadata"].get("document_title"),
                "document_code": item["metadata"].get("document_code"),
                "section": item["metadata"].get("section"),
                "page": item["metadata"].get("page"),
                "distance": item["distance"],
            }
            for item in matches
        ],
        "answer": answer,
    }

    with (LOG_DIR / "retrieval_logs.jsonl").open(
        "a", encoding="utf-8"
    ) as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def select_sources(matches):
    selected = []
    seen = set()

    for item in matches:
        meta = item["metadata"]

        key = (
            meta.get("document_code"),
            meta.get("page"),
        )

        if key in seen:
            continue

        seen.add(key)

        selected.append(
            SourceReference(
                document=meta.get("document_title", "Unknown document"),
                document_code=meta.get("document_code", "Unknown"),
                section=meta.get("section", "Not explicitly identified"),
                page=int(meta.get("page", 0)),
            )
        )

        if len(selected) >= 2:
            break

    return selected


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    question = request.question.strip()

    # Validate input before checking knowledge-base readiness.
    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    state = get_ingestion_state()

    if state["status"] != "ready":
        if state["status"] == "failed":
            raise HTTPException(
                status_code=503,
                detail=(
                    "The FinBase knowledge base could not be initialized. "
                    "Please try again later."
                )
            )

        raise HTTPException(
            status_code=503,
            detail=(
                "The FinBase knowledge base is initializing. "
                "Please try again shortly."
            )
        )

    request_started = time.perf_counter()

    conversation_id = request.conversation_id or str(uuid.uuid4())
    history = conversations.get(conversation_id, [])

    try:
        previous_user_questions = [
            item["content"]
            for item in history
            if item["role"] == "user"
        ]

        if previous_user_questions and is_follow_up(question):
            retrieval_query = previous_user_questions[-1] + " " + question
            relevant_history = history[-4:]
        else:
            retrieval_query = question
            relevant_history = []

        retrieval_started = time.perf_counter()
        matches = search_chunks(retrieval_query, TOP_K)
        retrieval_time = time.perf_counter() - retrieval_started

        relevant = [
            item for item in matches
            if item["distance"] <= MAX_DISTANCE
        ]

        generation_time = 0.0

        if not relevant:
            answer = ABSTENTION
            sources = []
            grounded = False
        else:
            generation_started = time.perf_counter()

            answer = generate_answer(
                question,
                relevant,
                relevant_history
            )

            generation_time = time.perf_counter() - generation_started

            sources = select_sources(relevant)
            grounded = bool(sources)

        history.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ])

        conversations[conversation_id] = history[-12:]

        log_query(question, relevant, answer)

        total_time = time.perf_counter() - request_started

        print(
            f"\n[FinBase Performance]"
            f"\nRetrieval: {retrieval_time:.2f}s"
            f"\nGemini generation: {generation_time:.2f}s"
            f"\nTotal: {total_time:.2f}s"
            f"\nRetrieved chunks: {len(relevant)}\n"
        )

        return ChatResponse(
            answer=answer,
            sources=sources,
            grounded=grounded,
            conversation_id=conversation_id,
        )

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to process the question: {str(exc)}"
        ) from exc
