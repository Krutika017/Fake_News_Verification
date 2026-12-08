"""FAISS (and optional ChromaDB) vector store for retrieved evidence chunks."""

from dataclasses import dataclass
from typing import List, Optional
import uuid

import faiss
import numpy as np

from config.settings import get_settings
from embeddings.embedder import embed_texts


@dataclass
class EvidenceChunk:
    text: str
    title: str
    source_name: str
    source_domain: str
    source_url: str
    publication_date: Optional[str]
    credibility_score: int
    credibility_tier: str
    relevance_score: float = 0.0


class FAISSEvidenceStore:
    """Per-request in-memory FAISS cosine-similarity index over retrieved article chunks."""

    def __init__(self) -> None:
        self._chunks: List[EvidenceChunk] = []
        self._index: Optional[faiss.IndexFlatIP] = None

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)

    def add_chunks(self, chunks: List[EvidenceChunk]) -> int:
        if not chunks:
            return 0
        vectors = embed_texts([c.text for c in chunks])
        if vectors.size == 0:
            return 0

        dim = vectors.shape[1]
        if self._index is None:
            self._index = faiss.IndexFlatIP(dim)
        self._index.add(vectors)
        self._chunks.extend(chunks)
        return len(chunks)

    def similarity_search(self, query: str, top_k: int = 8) -> List[EvidenceChunk]:
        if self._index is None or not self._chunks:
            return []
        q_vec = embed_texts([query])
        k = min(top_k, len(self._chunks))
        scores, indices = self._index.search(q_vec, k)

        results: List[EvidenceChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[idx]
            # Clamp cosine similarity to [0, 1]
            relevance = max(0.0, min(1.0, float(score)))
            results.append(
                EvidenceChunk(
                    text=chunk.text,
                    title=chunk.title,
                    source_name=chunk.source_name,
                    source_domain=chunk.source_domain,
                    source_url=chunk.source_url,
                    publication_date=chunk.publication_date,
                    credibility_score=chunk.credibility_score,
                    credibility_tier=chunk.credibility_tier,
                    relevance_score=round(relevance, 4),
                )
            )
        return results


class ChromaEvidenceStore:
    """Optional ChromaDB ephemeral collection wrapper when VECTOR_STORE=chromadb."""

    def __init__(self) -> None:
        import chromadb

        self._client = chromadb.EphemeralClient()
        self._collection = self._client.create_collection(name=f"ev_{uuid.uuid4().hex[:12]}")
        self._chunks: List[EvidenceChunk] = []

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)

    def add_chunks(self, chunks: List[EvidenceChunk]) -> int:
        if not chunks:
            return 0
        vectors = embed_texts([c.text for c in chunks]).tolist()
        ids = [f"chunk_{len(self._chunks) + i}" for i in range(len(chunks))]
        metadatas = [
            {
                "title": c.title,
                "source_name": c.source_name,
                "source_domain": c.source_domain,
                "source_url": c.source_url,
                "publication_date": c.publication_date or "",
                "credibility_score": c.credibility_score,
                "credibility_tier": c.credibility_tier,
            }
            for c in chunks
        ]
        self._collection.add(
            ids=ids,
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=metadatas,
        )
        self._chunks.extend(chunks)
        return len(chunks)

    def similarity_search(self, query: str, top_k: int = 8) -> List[EvidenceChunk]:
        if not self._chunks:
            return []
        q_vec = embed_texts([query]).tolist()
        k = min(top_k, len(self._chunks))
        res = self._collection.query(query_embeddings=q_vec, n_results=k)
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        results: List[EvidenceChunk] = []
        for doc, meta, dist in zip(docs, metas, dists):
            sim = max(0.0, min(1.0, 1.0 - float(dist) / 2.0))
            results.append(
                EvidenceChunk(
                    text=doc,
                    title=str(meta.get("title", "")),
                    source_name=str(meta.get("source_name", "")),
                    source_domain=str(meta.get("source_domain", "")),
                    source_url=str(meta.get("source_url", "")),
                    publication_date=str(meta.get("publication_date", "")) or None,
                    credibility_score=int(meta.get("credibility_score", 55)),
                    credibility_tier=str(meta.get("credibility_tier", "Tier 3 - General Web")),
                    relevance_score=round(sim, 4),
                )
            )
        return results


def create_evidence_store():
    """Factory returning the configured vector store (FAISS default or ChromaDB)."""
    settings = get_settings()
    if settings.vector_store.strip().lower() == "chromadb":
        return ChromaEvidenceStore()
    return FAISSEvidenceStore()
