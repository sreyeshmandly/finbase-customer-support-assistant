from functools import lru_cache
from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY, GEMINI_MODEL


@lru_cache(maxsize=1)
def get_gemini_client():
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Configure it in backend/.env."
        )

    return genai.Client(api_key=GEMINI_API_KEY)


def normalize_answer(text):
    if not text:
        return "I could not generate a response from the available information."

    replacements = {
        "\u00e2\u0082\u00b9": "\u20b9",
        "\u00e2\u201a\u00b9": "\u20b9",
        "\u00e2\u00b9": "\u20b9",
        "â¹": "\u20b9",
        "â‚¹": "\u20b9",
        "â¹": "\u20b9",
        "Rs. ": "\u20b9",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text.strip()


def generate_answer(question, context_chunks, history=None):
    client = get_gemini_client()

    # Limit prompt size while retaining the highest-ranked evidence.
    selected_chunks = context_chunks[:3]

    context_parts = []

    for i, item in enumerate(selected_chunks):
        meta = item["metadata"]

        context_parts.append(
            f"[Source {i + 1}]\n"
            f"Document: {meta.get('document_title')}\n"
            f"Code: {meta.get('document_code')}\n"
            f"Section: {meta.get('section')}\n"
            f"Merged PDF page: {meta.get('page')}\n"
            f"Evidence:\n{item['text'][:1800]}"
        )

    context = "\n\n".join(context_parts)

    conversation = ""
    if history:
        conversation = "\n".join(
            f"{item['role']}: {item['content']}"
            for item in history[-2:]
        )

    prompt = f"""
You are FinBase's financial customer support assistant.

Answer the customer's question using ONLY the supplied evidence.

Rules:
- Preserve all financial figures, rates, dates and conditions exactly.
- Never invent missing policy details.
- Use ₹ for verified rupee amounts.
- Never guess unreadable or corrupted financial figures.
- Distinguish business days from calendar days.
- For failed UPI debits, state T+2 business days only if supported.
- For Video KYC, include all supported requirements: original physical
  PAN card, blank white sheet, black or blue pen, high-speed internet,
  active camera and microphone, and GPS enabled to verify presence in India.
- Distinguish loan part-prepayment from full foreclosure.
- Prefer detailed policy evidence over FAQ summaries.
- If evidence is insufficient, clearly say the information is unavailable.
- Keep the answer concise and customer-friendly.
- Do not mention unsupported facts.

Previous conversation (reference resolution only):
{conversation}

Retrieved evidence:
{context}

Customer question:
{question}

Provide the answer directly. Use short bullets when useful.
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=400
        )
    )

    return normalize_answer(response.text)
