from functools import lru_cache

from google import genai
from google.genai import types

from app.config import (
    GEMINI_API_KEY,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
)


@lru_cache(maxsize=1)
def get_embedding_client():
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Configure it in backend/.env."
        )

    return genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(
            timeout=120000
        )
    )


def _embed_batch(texts, task_type):
    if not texts:
        return []

    client = get_embedding_client()

    print(
        f"[FinBase] Gemini embedding request started. "
        f"Model: {EMBEDDING_MODEL}, "
        f"Items: {len(texts)}, Task: {task_type}.",
        flush=True
    )

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBEDDING_DIMENSION,
        ),
    )

    embeddings = response.embeddings or []

    if len(embeddings) != len(texts):
        raise RuntimeError(
            f"Expected {len(texts)} embeddings, received {len(embeddings)}."
        )

    vectors = [item.values for item in embeddings]

    for vector in vectors:
        if not vector or len(vector) != EMBEDDING_DIMENSION:
            raise RuntimeError(
                "Gemini returned an unexpected embedding dimension."
            )

    print(
        f"[FinBase] Gemini embedding request completed. "
        f"Items: {len(vectors)}.",
        flush=True
    )

    return vectors


def embed_texts(texts):
    return _embed_batch(
        texts,
        task_type="RETRIEVAL_DOCUMENT"
    )


def embed_query(text):
    vectors = _embed_batch(
        [text],
        task_type="RETRIEVAL_QUERY"
    )

    return vectors[0]
