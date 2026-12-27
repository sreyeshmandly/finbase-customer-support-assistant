import os

# Limit CPU thread usage to reduce memory and CPU pressure.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from functools import lru_cache
from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu"
    )


def embed_texts(texts):
    model = get_embedding_model()

    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=4,
        convert_to_numpy=True
    )

    return vectors.tolist()


def embed_query(text):
    model = get_embedding_model()

    vector = model.encode(
        [text],
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=1,
        convert_to_numpy=True
    )

    return vector[0].tolist()
