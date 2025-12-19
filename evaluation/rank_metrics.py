"""
NeuralRank — Ranking Evaluation Metrics

Implements standard information-retrieval metrics (NDCG, MAP, MRR,
Recall, Precision) computed per-query and averaged.  Used for offline
evaluation of the LTR model and the full search pipeline.
"""

import logging
import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class RankingMetrics:
    """
    Computes IR evaluation metrics at configurable cut-off depths.
    Supports NDCG@k, MAP@k, Recall@k, Precision@k, and MRR@k.
    """

    def __init__(self, config: dict):
        self.config = config
        self.metric_names = config["evaluation"]["metrics"]

    def evaluate(
        self,
        y_true: np.ndarray,
        y_score: np.ndarray,
        qids: np.ndarray,
    ) -> Dict[str, float]:
        """Evaluate all configured metrics averaged across queries."""
        results = {}
        for metric_name in self.metric_names:
            try:
                value = self._compute_metric(metric_name, y_true, y_score, qids)
                results[metric_name] = value
            except Exception as e:
                logger.warning(f"Failed to compute {metric_name}: {e}")
        return results

    def _compute_metric(self, name: str, y_true: np.ndarray, y_score: np.ndarray, qids: np.ndarray) -> float:
        """Compute a single metric averaged over all queries."""
        unique_qids = np.unique(qids)
        per_query_scores = []

        for qid in unique_qids:
            mask = qids == qid
            q_true = y_true[mask]
            q_score = y_score[mask]
            per_query_scores.append(self._eval_single(name, q_true, q_score))

        return float(np.mean(per_query_scores))

    def _eval_single(self, name: str, y_true: np.ndarray, y_score: np.ndarray) -> float:
        """Dispatch a metric name to the appropriate scorer."""
        if name.startswith("ndcg@"):
            k = int(name.split("@")[1])
            return self._ndcg_at_k(y_true, y_score, k)
        elif name.startswith("map@"):
            k = int(name.split("@")[1])
            return self._map_at_k(y_true, y_score, k)
        elif name.startswith("recall@"):
            k = int(name.split("@")[1])
            return self._recall_at_k(y_true, y_score, k)
        elif name.startswith("precision@"):
            k = int(name.split("@")[1])
            return self._precision_at_k(y_true, y_score, k)
        elif name.startswith("mrr@"):
            k = int(name.split("@")[1])
            return self._mrr_at_k(y_true, y_score, k)
        return 0.0

    def _dcg(self, y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
        """Discounted Cumulative Gain at position k."""
        order = np.argsort(y_score)[::-1]
        y_true_sorted = y_true[order][:k]
        dcg = y_true_sorted[0] if len(y_true_sorted) > 0 else 0.0
        for i in range(1, len(y_true_sorted)):
            dcg += y_true_sorted[i] / math.log2(i + 1)
        return dcg

    def _ndcg_at_k(self, y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
        """Normalized Discounted Cumulative Gain at position k."""
        dcg = self._dcg(y_true, y_score, k)
        ideal = self._dcg(y_true, np.sort(y_true)[::-1], k)
        return dcg / ideal if ideal > 0 else 0.0

    def _map_at_k(self, y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
        """Mean Average Precision at position k."""
        order = np.argsort(y_score)[::-1]
        y_true_sorted = y_true[order][:k]
        relevant = np.sum(y_true_sorted)

        if relevant == 0:
            return 0.0

        ap = 0.0
        count = 0
        for i, rel in enumerate(y_true_sorted):
            if rel > 0:
                count += 1
                ap += count / (i + 1)

        return ap / min(relevant, k)

    def _recall_at_k(self, y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
        """Recall at position k."""
        order = np.argsort(y_score)[::-1]
        y_true_sorted = y_true[order][:k]
        total_relevant = np.sum(y_true)
        if total_relevant == 0:
            return 0.0
        return np.sum(y_true_sorted) / total_relevant

    def _precision_at_k(self, y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
        """Precision at position k."""
        order = np.argsort(y_score)[::-1]
        y_true_sorted = y_true[order][:k]
        return np.sum(y_true_sorted) / min(k, len(y_true_sorted))

    def _mrr_at_k(self, y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
        """Mean Reciprocal Rank at position k."""
        order = np.argsort(y_score)[::-1]
        y_true_sorted = y_true[order][:k]
        for i, rel in enumerate(y_true_sorted):
            if rel > 0:
                return 1.0 / (i + 1)
        return 0.0


class SearchQualityEvaluator:
    """
    High-level evaluator that takes relevance judgements and ranked lists
    and produces aggregate metric scores.
    """

    def __init__(self, config: dict):
        self.config = config
        self.metrics = RankingMetrics(config)

    def evaluate_results(
        self,
        qid_to_relevant: Dict[int, Set[int]],
        qid_to_ranked: Dict[int, List[Tuple[int, float]]],
    ) -> Dict[str, float]:
        """Evaluate all configured metrics from relevance judgements and ranked lists."""
        all_scores = {}
        for metric in self.config["evaluation"]["metrics"]:
            query_scores = []
            for qid in qid_to_relevant:
                relevant = qid_to_relevant[qid]
                ranked = qid_to_ranked.get(qid, [])

                y_true = np.array([1 if doc_id in relevant else 0 for doc_id, _ in ranked])
                y_score = np.array([score for _, score in ranked])

                query_scores.append(self.metrics._eval_single(metric, y_true, y_score))

            all_scores[metric] = float(np.mean(query_scores)) if query_scores else 0.0

        return all_scores
