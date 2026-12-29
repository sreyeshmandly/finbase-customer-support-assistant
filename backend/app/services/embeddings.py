import re
import time
from functools import lru_cache

from google import genai
from google.genai import types

from app.config import (
    GEMINI_API_KEY,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
)


# Keep embedding requests below the Free Tier rate limit.
MIN_SECONDS_BETWEEN_REQUESTS = 25
MAX_RETRIES = 5

_last_request_at = 0.0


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


def _wait_for_request_slot():
    global _last_request_at

    elapsed = time.monotonic() - _last_request_at
    remaining = MIN_SECONDS_BETWEEN_REQUESTS - elapsed

    if remaining > 0:
        print(
            f"[FinBase] Rate-limit protection: waiting "
            f"{remaining:.1f} seconds.",
            flush=True
        )
        time.sleep(remaining)

    _last_request_at = time.monotonic()


def _retry_delay(error, attempt):
    message = str(error)

    match = re.search(
        r"retry in ([0-9.]+)s",
        message,
        re.IGNORECASE
    )

    if match:
        return float(match.group(1)) + 2

    match = re.search(
        r'"retryDelay":\s*"([0-9]+)s"',
        message
    )

    if match:
        return float(match.group(1)) + 2

    return min(30 * (2 ** attempt), 120)


def _embed_batch(texts, task_type):
    if not texts:
        return []

    client = get_embedding_client()

    for attempt in range(MAX_RETRIES + 1):
        _wait_for_request_slot()

        print(
            f"[FinBase] Gemini embedding request started. "
            f"Model: {EMBEDDING_MODEL}, "
            f"Items: {len(texts)}, "
            f"Task: {task_type}, "
            f"Attempt: {attempt + 1}.",
            flush=True
        )

        try:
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
                    f"Expected {len(texts)} embeddings, "
                    f"received {len(embeddings)}."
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

        except Exception as error:
            error_message = str(error)

            is_rate_limit = (
                "429" in error_message
                or "RESOURCE_EXHAUSTED" in error_message
            )

            if not is_rate_limit or attempt >= MAX_RETRIES:
                raise

            delay = _retry_delay(error, attempt)

            print(
                f"[FinBase] Gemini rate limit reached. "
                f"Retrying in {delay:.1f} seconds. "
                f"Attempt {attempt + 1}/{MAX_RETRIES}.",
                flush=True
            )

            time.sleep(delay)

    raise RuntimeError("Gemini embedding retries exhausted.")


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
