import pytest
from pydantic import ValidationError
from fastapi import HTTPException

from app.schemas.chat_schema import ChatRequest
from app.routes import chat as chat_route


@pytest.fixture(autouse=True)
def reset_conversations(tmp_path, monkeypatch):
    chat_route.conversations.clear()
    monkeypatch.setattr(chat_route, "LOG_DIR", tmp_path)
    monkeypatch.setattr(
        chat_route,
        "get_ingestion_state",
        lambda: {
            "status": "ready",
            "indexed_chunks": 1,
            "error": None
        }
    )


def sample_match(page=2):
    return {
        "text": "A penalty of 1.00% is deducted from the contracted interest rate.",
        "metadata": {
            "source": "sample_1_merged.pdf",
            "document_title": "FinBase Fixed Deposits & Wealth Products Master Guidelines",
            "document_code": "FB-POL-FDW-2026-V3",
            "section": "Section 2: Premature Liquidation and Penalties",
            "page": page,
        },
        "distance": 0.20,
    }


def test_grounded_financial_answer(monkeypatch):
    monkeypatch.setattr(
        chat_route,
        "search_chunks",
        lambda *args: [sample_match()]
    )

    monkeypatch.setattr(
        chat_route,
        "generate_answer",
        lambda *args: "A penalty of 1.00% is deducted."
    )

    response = chat_route.chat(
        ChatRequest(question="What is the premature withdrawal penalty?")
    )

    assert response.grounded is True
    assert "1.00%" in response.answer
    assert len(response.sources) > 0
    assert response.sources[0].page == 2


def test_unsupported_question_abstains(monkeypatch):
    monkeypatch.setattr(
        chat_route,
        "search_chunks",
        lambda *args: []
    )

    response = chat_route.chat(
        ChatRequest(question="Who invented the telephone?")
    )

    assert response.grounded is False
    assert response.sources == []
    assert "could not find sufficient information" in response.answer.lower()


def test_follow_up_retains_conversation_context(monkeypatch):
    captured = {}

    monkeypatch.setattr(
        chat_route,
        "search_chunks",
        lambda query, top_k: (
            captured.update(retrieval_query=query) or [sample_match()]
        )
    )

    def fake_generate(question, matches, history):
        captured["history"] = history
        return "Zero interest is payable within seven days."

    monkeypatch.setattr(
        chat_route,
        "generate_answer",
        fake_generate
    )

    conversation_id = "test-follow-up"

    chat_route.chat(
        ChatRequest(
            question="What is the premature withdrawal penalty for a fixed deposit?",
            conversation_id=conversation_id
        )
    )

    response = chat_route.chat(
        ChatRequest(
            question="What happens if I close it within 7 days?",
            conversation_id=conversation_id
        )
    )

    assert response.grounded is True
    assert "seven days" in response.answer.lower()
    assert "fixed deposit" in captured["retrieval_query"].lower()
    assert len(captured["history"]) >= 2


def test_empty_question_rejected():
    with pytest.raises(ValidationError):
        ChatRequest(question="")


def test_empty_question_route_rejected():
    with pytest.raises(HTTPException) as exc:
        chat_route.chat(ChatRequest.model_construct(question=" "))

    assert exc.value.status_code == 400

