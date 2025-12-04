"""
NeuralRank — Inverted Index

Memory-resident inverted index with BM25 (Okapi) scoring, field-level
weighting, positional postings, and serialization support.
"""

import logging
import struct
import math
from typing import Dict, List, Set, Optional, Tuple
from collections import defaultdict, Counter
from dataclasses import dataclass
from pathlib import Path
import pickle

logger = logging.getLogger(__name__)


@dataclass
class PostingEntry:
    """Single posting representing a term occurrence in a document."""

    doc_id: int
    term_frequency: int
    positions: List[int] = None

    def __post_init__(self):
        if self.positions is None:
            self.positions = []


@dataclass
class Document:
    """Stored document with field text, metadata, and optional dense vector."""

    doc_id: int
    fields: Dict[str, str]
    metadata: Dict = None
    vector: List[float] = None
    timestamp: float = 0.0

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class InvertedIndex:
    """
    In-memory inverted index supporting BM25 scoring with configurable
    field weights, stopword filtering, and incremental document updates.
    """

    def __init__(self, config: dict):
        self.config = config
        self.index_config = config["indexing"]["inverted_index"]
        self.postings: Dict[str, List[PostingEntry]] = {}
        self.doc_count: int = 0
        self.doc_lengths: Dict[int, int] = {}
        self.doc_store: Dict[int, Document] = {}
        self.avg_doc_length: float = 0.0
        self.field_limits: Dict[str, int] = {}
        self._dirty = False

    def add_document(self, doc: Document):
        """Index a document across all its text fields."""
        doc_id = doc.doc_id
        self.doc_store[doc_id] = doc
        total_length = 0

        for field_name, field_text in doc.fields.items():
            tokens = self._tokenize(field_text)
            field_weight = self._get_field_weight(field_name)
            tf = Counter(tokens)

            for token, count in tf.items():
                weighted_count = int(count * field_weight)
                if token not in self.postings:
                    self.postings[token] = []
                self.postings[token].append(
                    PostingEntry(doc_id=doc_id, term_frequency=weighted_count)
                )

            total_length += len(tokens)

        self.doc_lengths[doc_id] = total_length
        self.doc_count += 1
        self.avg_doc_length = (
            (self.avg_doc_length * (self.doc_count - 1) + total_length)
            / self.doc_count
        )
        self._dirty = True

    def remove_document(self, doc_id: int):
        """Remove a document and clean up its postings."""
        doc = self.doc_store.pop(doc_id, None)
        if doc is None:
            return

        for field_text in doc.fields.values():
            tokens = set(self._tokenize(field_text))
            for token in tokens:
                if token in self.postings:
                    self.postings[token] = [
                        p for p in self.postings[token] if p.doc_id != doc_id
                    ]
                    if not self.postings[token]:
                        del self.postings[token]

        self.doc_count -= 1
        self._dirty = True

    def search(self, query: str, top_k: int = 100, k1: float = 1.2, b: float = 0.75) -> List[Tuple[int, float]]:
        """Score all matching documents using Okapi BM25 and return top-k."""
        tokens = self._tokenize(query)
        scores = defaultdict(float)

        for token in tokens:
            postings_list = self.postings.get(token, [])
            df = len(postings_list)
            idf = math.log((self.doc_count - df + 0.5) / (df + 0.5) + 1.0)

            for posting in postings_list:
                doc_id = posting.doc_id
                tf = posting.term_frequency
                doc_len = self.doc_lengths.get(doc_id, 1)
                numerator = tf * (k1 + 1)
                denominator = tf + k1 * (1 - b + b * doc_len / self.avg_doc_length)
                bm25_score = idf * numerator / denominator
                scores[doc_id] += bm25_score

        sorted_docs = sorted(scores.items(), key=lambda x: -x[1])
        return sorted_docs[:top_k]

    def get_document(self, doc_id: int) -> Optional[Document]:
        """Retrieve a document by ID from the in-memory store."""
        return self.doc_store.get(doc_id)

    def get_term_frequency(self, term: str, doc_id: int) -> int:
        """Return the term frequency for a specific term in a document."""
        for posting in self.postings.get(term, []):
            if posting.doc_id == doc_id:
                return posting.term_frequency
        return 0

    def get_document_frequency(self, term: str) -> int:
        """Return the number of documents containing the given term."""
        return len(self.postings.get(term, []))

    def get_collection_stats(self) -> Dict:
        """Return aggregate statistics about the index."""
        total_postings = sum(len(p) for p in self.postings.values())
        return {
            "num_documents": self.doc_count,
            "unique_terms": len(self.postings),
            "total_postings": total_postings,
            "avg_doc_length": round(self.avg_doc_length, 2),
            "index_size_bytes": self._estimate_size(),
        }

    def save(self, path: str):
        """Persist the index to disk using pickle serialization."""
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "postings": self.postings,
            "doc_count": self.doc_count,
            "doc_lengths": self.doc_lengths,
            "avg_doc_length": self.avg_doc_length,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        logger.info(f"Index saved to {path} ({len(self.postings)} terms, {self.doc_count} docs)")
        self._dirty = False

    def load(self, path: str):
        """Load a previously persisted index from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.postings = data["postings"]
        self.doc_count = data["doc_count"]
        self.doc_lengths = data["doc_lengths"]
        self.avg_doc_length = data["avg_doc_length"]
        logger.info(f"Index loaded from {path} ({len(self.postings)} terms, {self.doc_count} docs)")

    def _tokenize(self, text: str) -> List[str]:
        """Lowercase, split, and optionally filter stopwords."""
        import re
        text = text.lower()
        tokens = re.findall(r'\w+', text)
        stopwords = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at",
                     "to", "for", "of", "and", "or", "it", "its", "this", "that"}
        if self.index_config.get("stopwords_filter", True):
            tokens = [t for t in tokens if t not in stopwords]
        return tokens

    def _get_field_weight(self, field_name: str) -> float:
        """Look up the configured weight for a given field name."""
        weights = self.config["retrieval"]["bm25"]["field_weights"]
        return weights.get(field_name, 1.0)

    def _estimate_size(self) -> int:
        """Rough byte-size estimate of the in-memory index."""
        return sum(
            len(term) + 8 * len(postings)
            for term, postings in self.postings.items()
        )
