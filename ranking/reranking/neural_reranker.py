"""
NeuralRank — Neural Reranker

Provides cross-encoder and ColBERT reranking implementations for
fine-grained relevance scoring of top-k candidates.
"""

import logging
from typing import List, Tuple, Optional
from dataclasses import dataclass

import numpy as np
import torch

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """
    Cross-encoder reranker using a pre-trained MS MARCO model to
    jointly score (query, document) pairs for fine-grained relevance.
    """

    def __init__(self, config: dict):
        self.config = config
        self.rerank_config = config["ranking"]["reranking"]
        self.model_name = self.rerank_config.get(
            "model_name", "cross-encoder/ms-marco-MiniLM-L6-v2"
        )
        self.batch_size = self.rerank_config.get("batch_size", 32)
        self.max_seq_length = self.rerank_config.get("max_seq_length", 256)
        self.top_k_rerank = self.rerank_config.get("top_k_rerank", 50)
        self._model = None

    @property
    def model(self):
        """Lazily load the cross-encoder model on first use."""
        if self._model is None:
            from sentence_transformers.cross_encoder import CrossEncoder
            self._model = CrossEncoder(
                self.model_name,
                max_length=self.max_seq_length,
                device="cuda" if torch.cuda.is_available() and self.rerank_config.get("use_gpu", True) else "cpu",
            )
            logger.info(f"Cross-encoder loaded: {self.model_name}")
        return self._model

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[int, str, float]],
    ) -> List[Tuple[int, float]]:
        """Re-score candidates using the cross-encoder and return sorted results."""
        candidates = candidates[:self.top_k_rerank]
        if not candidates:
            return []

        pairs = [(query, doc_text) for _, doc_text, _ in candidates]
        scores = self.model.predict(
            pairs, batch_size=self.batch_size, show_progress_bar=False
        )

        doc_scores = []
        for (doc_id, _, bm25_score), ce_score in zip(candidates, scores):
            combined = float(ce_score)
            doc_scores.append((doc_id, combined))

        return sorted(doc_scores, key=lambda x: -x[1])

    def score_pair(self, query: str, document_text: str) -> float:
        """Score a single (query, document) pair."""
        return float(self.model.predict([(query, document_text)])[0])


class ColBERTReranker:
    """Placeholder ColBERT-style late-interaction reranker."""

    def __init__(self, config: dict):
        self.config = config

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[int, str, float]],
    ) -> List[Tuple[int, float]]:
        """Pass-through reranking (ColBERT not yet implemented)."""
        return [(doc_id, score) for doc_id, _, score in candidates]


class RerankerFactory:
    """Factory for creating reranker instances by model type."""

    @staticmethod
    def create(model_type: str, config: dict):
        if model_type == "cross-encoder":
            return CrossEncoderReranker(config)
        elif model_type == "colbert":
            return ColBERTReranker(config)
        else:
            return CrossEncoderReranker(config)
