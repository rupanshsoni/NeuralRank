"""
NeuralRank — Ranking Feature Extraction

Computes multi-signal feature vectors for each query–document pair.
Feature groups include relevance scores, query-document overlap,
popularity metrics, freshness signals, user behaviour, and contextual
features.
"""

import logging
import math
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta

import numpy as np

from indexing.inverted_index.inverted_index import Document
from retrieval.retriever import RetrievalResult

logger = logging.getLogger(__name__)


class RankingFeatureExtractor:
    """
    Extracts a fixed-schema feature vector from a (query, document) pair
    by delegating to group-specific extractors.
    """

    def __init__(self, config: dict):
        self.config = config
        self.feature_config = config["ranking"]["features"]

    def extract(
        self,
        query: str,
        result: RetrievalResult,
        user_context: Optional[Dict] = None,
    ) -> Dict[str, float]:
        """Compute all configured feature groups for a single candidate."""
        features = {}

        for group_name, feature_names in self.feature_config["groups"].items():
            extractor = getattr(self, f"_extract_{group_name}", None)
            if extractor:
                group_features = extractor(query, result, user_context or {})
                features.update(group_features)

        return features

    # ------------------------------------------------------------------
    # Feature group extractors
    # ------------------------------------------------------------------

    def _extract_relevance(self, query: str, result: RetrievalResult, ctx: Dict) -> Dict[str, float]:
        """Retrieval-stage relevance signals."""
        doc = result.document
        return {
            "bm25_score": result.features.get("bm25_score", 0.0),
            "vector_similarity": result.features.get("ann_score", result.score),
            "semantic_similarity": result.score,
            "tfidf_cosine": result.features.get("bm25_score", 0.0),
        }

    def _extract_query_doc(self, query: str, result: RetrievalResult, ctx: Dict) -> Dict[str, float]:
        """Lexical overlap features between query and document fields."""
        doc = result.document
        if doc is None:
            return {
                "query_length": len(query.split()),
                "doc_length": 0,
                "title_match_ratio": 0.0,
                "body_match_ratio": 0.0,
                "exact_match": 0.0,
            }

        query_tokens = set(query.lower().split())
        title = doc.fields.get("title", "")
        body = doc.fields.get("body", "")
        title_tokens = set(title.lower().split())
        body_tokens = set(body.lower().split())

        title_overlap = len(query_tokens & title_tokens) / max(len(query_tokens), 1)
        body_overlap = len(query_tokens & body_tokens) / max(len(query_tokens), 1)
        exact_match = 1.0 if query.lower() in title.lower() else 0.0

        return {
            "query_length": len(query_tokens),
            "doc_length": len(body_tokens) + len(title_tokens),
            "title_match_ratio": title_overlap,
            "body_match_ratio": body_overlap,
            "exact_match": exact_match,
        }

    def _extract_popularity(self, query: str, result: RetrievalResult, ctx: Dict) -> Dict[str, float]:
        """Engagement and popularity signals from document metadata."""
        doc = result.document
        meta = doc.metadata if doc else {}
        return {
            "click_count": float(meta.get("click_count", 0)),
            "impression_count": float(meta.get("impression_count", 0)),
            "ctr_7d": float(meta.get("ctr_7d", 0)),
            "ctr_30d": float(meta.get("ctr_30d", 0)),
        }

    def _extract_freshness(self, query: str, result: RetrievalResult, ctx: Dict) -> Dict[str, float]:
        """Temporal freshness features based on document age."""
        doc = result.document
        now = datetime.now()

        if doc and doc.timestamp:
            doc_age_hours = (now - datetime.fromtimestamp(doc.timestamp)).total_seconds() / 3600
            freshness_score = math.exp(-doc_age_hours / 168.0)
        else:
            doc_age_hours = 8760
            freshness_score = 0.0

        return {
            "doc_age_hours": doc_age_hours,
            "last_updated_hours": doc_age_hours,
            "freshness_score": freshness_score,
        }

    def _extract_user_signals(self, query: str, result: RetrievalResult, ctx: Dict) -> Dict[str, float]:
        """Per-user behavioural signals for personalized ranking."""
        return {
            "user_click_rate": float(ctx.get("click_rate", 0)),
            "user_dwell_time_avg": float(ctx.get("dwell_time_avg", 0)),
            "user_previous_clicks": float(ctx.get("previous_clicks", 0)),
        }

    def _extract_contextual(self, query: str, result: RetrievalResult, ctx: Dict) -> Dict[str, float]:
        """Session-level contextual features (time, device, location)."""
        now = datetime.now()
        return {
            "hour_of_day": float(now.hour),
            "day_of_week": float(now.weekday()),
            "device_type": float(ctx.get("device", {}).get("type", 0)),
            "location_score": float(ctx.get("location", {}).get("relevance", 0.5)),
        }

    def get_feature_names(self) -> List[str]:
        """Return a flat list of all feature names across groups."""
        names = []
        for group_name, feature_names in self.feature_config["groups"]:
            names.extend(feature_names)
        return names
