"""
NeuralRank — Retrieval Layer

Implements BM25, ANN (FAISS), and Hybrid (RRF / weighted merge) retrievers
that produce an initial candidate set for the downstream ranking stages.
"""

import logging
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass

import numpy as np

from indexing.inverted_index.inverted_index import InvertedIndex, Document
from indexing.vector_index.vector_indexer import FAISSVectorIndex, EmbeddingEncoder

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Container for a single retrieval hit with provenance tracking."""

    doc_id: int
    score: float
    method: str  # bm25, ann, hybrid
    document: Optional[Document] = None
    features: Dict[str, float] = None

    def __post_init__(self):
        if self.features is None:
            self.features = {}


class BM25Retriever:
    """Sparse retriever backed by an inverted index with Okapi BM25 scoring."""

    def __init__(self, config: dict, inverted_index: InvertedIndex):
        self.config = config
        self.bm25_config = config["retrieval"]["bm25"]
        self.index = inverted_index

    def search(self, query: str, top_k: int = 100) -> List[RetrievalResult]:
        """Score and retrieve the top-k documents by BM25 relevance."""
        k1 = self.bm25_config.get("k1", 1.2)
        b = self.bm25_config.get("b", 0.75)
        raw_results = self.index.search(query, top_k=top_k, k1=k1, b=b)

        results = []
        for doc_id, score in raw_results:
            doc = self.index.get_document(doc_id)
            results.append(RetrievalResult(
                doc_id=doc_id,
                score=float(score),
                method="bm25",
                document=doc,
            ))

        return results


class ANNRetriever:
    """Dense retriever using FAISS approximate nearest-neighbour search."""

    def __init__(self, config: dict, vector_index: FAISSVectorIndex, encoder: EmbeddingEncoder):
        self.config = config
        self.ann_config = config["retrieval"]["ann"]
        self.vector_index = vector_index
        self.encoder = encoder

    def search(self, query: str, top_k: int = 100) -> List[RetrievalResult]:
        """Encode the query and retrieve nearest neighbours from the vector index."""
        query_vector = self.encoder.encode_query(query)
        raw_results = self.vector_index.search(query_vector, top_k=top_k)

        results = []
        for doc_id, score in raw_results:
            results.append(RetrievalResult(
                doc_id=doc_id,
                score=float(score),
                method="ann",
            ))

        return results


class HybridRetriever:
    """
    Fuses BM25 and ANN results via Reciprocal Rank Fusion (RRF) or
    weighted linear combination.
    """

    def __init__(
        self,
        config: dict,
        bm25_retriever: BM25Retriever,
        ann_retriever: ANNRetriever,
    ):
        self.config = config
        self.hybrid_config = config["retrieval"]["hybrid"]
        self.bm25 = bm25_retriever
        self.ann = ann_retriever

    def search(self, query: str, top_k: Optional[int] = None) -> List[RetrievalResult]:
        """Run both retrievers and merge results with the configured strategy."""
        top_k = top_k or self.hybrid_config.get("top_k_final", 200)
        bm25_top_k = max(top_k * 2, 500)
        ann_top_k = max(top_k * 2, 500)

        bm25_results = self.bm25.search(query, top_k=bm25_top_k)
        ann_results = self.ann.search(query, top_k=ann_top_k)

        strategy = self.hybrid_config.get("strategy", "rrf")

        if strategy == "rrf":
            merged = self._reciprocal_rank_fusion(bm25_results, ann_results)
        elif strategy == "weighted":
            merged = self._weighted_merge(bm25_results, ann_results)
        else:
            merged = self._reciprocal_rank_fusion(bm25_results, ann_results)

        return merged[:top_k]

    def _reciprocal_rank_fusion(
        self,
        bm25_results: List[RetrievalResult],
        ann_results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """Merge two ranked lists using Reciprocal Rank Fusion (RRF)."""
        rrf_k = self.hybrid_config.get("rrf_k", 60)
        scores: Dict[int, float] = {}
        doc_map: Dict[int, RetrievalResult] = {}

        for rank, result in enumerate(bm25_results):
            scores[result.doc_id] = scores.get(result.doc_id, 0) + 1.0 / (rrf_k + rank + 1)
            doc_map[result.doc_id] = result

        for rank, result in enumerate(ann_results):
            scores[result.doc_id] = scores.get(result.doc_id, 0) + 1.0 / (rrf_k + rank + 1)
            if result.doc_id not in doc_map:
                doc_map[result.doc_id] = result
            else:
                doc_map[result.doc_id].features["ann_score"] = result.score

        sorted_docs = sorted(scores.items(), key=lambda x: -x[1])
        results = []
        for doc_id, score in sorted_docs:
            result = doc_map[doc_id]
            result.score = score
            result.method = "hybrid_rrf"
            results.append(result)

        return results

    def _weighted_merge(
        self,
        bm25_results: List[RetrievalResult],
        ann_results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """Merge two ranked lists using weighted score combination."""
        bm25_weight = self.hybrid_config.get("bm25_weight", 0.3)
        vector_weight = self.hybrid_config.get("vector_weight", 0.7)

        bm25_scores = {r.doc_id: self._normalize_score(r.score) for r in bm25_results}
        ann_scores = {r.doc_id: self._normalize_score(r.score) for r in ann_results}

        all_doc_ids = set(list(bm25_scores.keys()) + list(ann_scores.keys()))
        merged = []
        for doc_id in all_doc_ids:
            score = (
                bm25_weight * bm25_scores.get(doc_id, 0)
                + vector_weight * ann_scores.get(doc_id, 0)
            )
            merged.append(RetrievalResult(
                doc_id=doc_id,
                score=score,
                method="hybrid_weighted",
            ))

        return sorted(merged, key=lambda x: -x.score)

    def _normalize_score(self, score: float) -> float:
        """Clamp a raw score into [0, 1]."""
        return max(0.0, min(1.0, score * 5.0))
