from functools import lru_cache
from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_texts(texts):
    model = get_embedding_model()

    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32
    )

    return vectors.tolist()


def embed_query(text):
    model = get_embedding_model()

    vector = model.encode(
        [text],
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=1
    )

    return vector[0].tolist()
