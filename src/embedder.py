from __future__ import annotations

from functools import lru_cache
from typing import Iterable, List
import numpy as np
from sentence_transformers import SentenceTransformer
from .config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_texts(texts: Iterable[str]) -> np.ndarray:
    """Return L2-normalized embeddings suitable for FAISS inner-product search."""
    text_list: List[str] = list(texts)
    if not text_list:
        return np.empty((0, 384), dtype="float32")

    model = get_embedding_model()
    vectors = model.encode(
        text_list,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return vectors.astype("float32")
