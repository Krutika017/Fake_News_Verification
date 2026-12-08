"""Sentence Transformer embeddings and LangChain text chunking."""

from functools import lru_cache
from typing import List

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from config.settings import get_settings


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the SentenceTransformer model."""
    settings = get_settings()
    return SentenceTransformer(settings.embedding_model)


def chunk_text(text: str) -> List[str]:
    """Split article text into overlapping semantic chunks via LangChain."""
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    return [c.strip() for c in chunks if len(c.strip()) >= 40]


def embed_texts(texts: List[str]) -> np.ndarray:
    """Compute L2-normalized dense embeddings for cosine similarity search."""
    if not texts:
        return np.empty((0, 384), dtype="float32")
    model = get_embedding_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vectors, dtype="float32")
