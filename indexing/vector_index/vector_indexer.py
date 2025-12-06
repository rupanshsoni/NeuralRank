"""
NeuralRank — FAISS Vector Index & Embedding Encoder

Provides dense vector storage and approximate nearest-neighbour (ANN)
search backed by FAISS.  Supports IVF-PQ and Flat index types with
inner-product or L2 distance metrics.
"""

import logging
import pickle
import time
from typing import List, Optional, Tuple, Dict
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingEncoder:
    """
    Lazy-loaded sentence-transformer encoder that produces normalised
    dense embeddings for documents and queries.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """Encode a batch of texts into dense vectors."""
        return self.model.encode(
            texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True
        )

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a dense vector."""
        return self.model.encode([query], normalize_embeddings=True)[0]

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()


class FAISSVectorIndex:
    """
    FAISS-backed vector index supporting Flat and IVF-PQ index types.
    Handles index creation, training, insertion, search, and persistence.
    """

    def __init__(self, config: dict):
        self.config = config
        self.vector_config = config["indexing"]["vector_index"]
        self.dimension = self.vector_config.get("dimension", 384)
        self.metric = self.vector_config.get("metric", "ip")
        self.index_type = self.vector_config.get("index_type", "Flat")
        self.nprobe = self.vector_config.get("nprobe", 128)
        self._index = None
        self._doc_id_map: List[int] = []
        self._is_trained = False

    @property
    def index(self):
        """Lazily create the underlying FAISS index on first access."""
        import faiss
        if self._index is None:
            if self.metric == "ip":
                metric_type = faiss.METRIC_INNER_PRODUCT
            else:
                metric_type = faiss.METRIC_L2

            if self.index_type == "Flat":
                self._index = faiss.IndexFlatIP(self.dimension)
            elif "IVF" in self.index_type or "PQ" in self.index_type:
                quantizer = faiss.IndexFlatIP(self.dimension)
                nlist = 4096
                m = 64
                self._index = faiss.IndexIVFPQ(quantizer, self.dimension, nlist, m, 8)
                self._index.metric_type = metric_type
            else:
                self._index = faiss.IndexFlatIP(self.dimension)

            self._is_trained = True
        return self._index

    def add_embeddings(self, doc_ids: List[int], embeddings: np.ndarray):
        """Add dense vectors to the index and map them to document IDs."""
        if len(doc_ids) != len(embeddings):
            raise ValueError("doc_ids and embeddings must have same length")

        embeddings = embeddings.astype(np.float32)
        if not self._is_trained and hasattr(self.index, "train"):
            logger.info(f"Training FAISS index on {len(embeddings)} vectors")
            self.index.train(embeddings)
            self._is_trained = True

        self.index.add(embeddings)
        self._doc_id_map.extend(doc_ids)
        logger.info(f"Added {len(doc_ids)} vectors (total: {self.index.ntotal})")

    def search(self, query_vector: np.ndarray, top_k: int = 100) -> List[Tuple[int, float]]:
        """Return the top-k nearest neighbours for a query vector."""
        query_vector = query_vector.astype(np.float32).reshape(1, -1)

        original_nprobe = None
        if hasattr(self.index, "nprobe"):
            original_nprobe = self.index.nprobe
            self.index.nprobe = self.nprobe

        distances, indices = self.index.search(query_vector, top_k)

        if original_nprobe is not None:
            self.index.nprobe = original_nprobe

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx >= 0 and idx < len(self._doc_id_map):
                doc_id = self._doc_id_map[int(idx)]
                score = float(dist)
                if self.metric == "ip":
                    score = max(0.0, (score + 1.0) / 2.0)
                results.append((doc_id, score))

        return results

    def save(self, path: str):
        """Write the FAISS index and ID mapping to disk."""
        import faiss
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path_obj))
        with open(path_obj.parent / "doc_id_map.pkl", "wb") as f:
            pickle.dump(self._doc_id_map, f)
        logger.info(f"FAISS index saved to {path} ({self.index.ntotal} vectors)")

    def load(self, path: str):
        """Load a FAISS index and ID mapping from disk."""
        import faiss
        path_obj = Path(path)
        self._index = faiss.read_index(str(path_obj))
        with open(path_obj.parent / "doc_id_map.pkl", "rb") as f:
            self._doc_id_map = pickle.load(f)
        self._is_trained = True
        logger.info(f"FAISS index loaded from {path} ({self.index.ntotal} vectors)")

    def get_stats(self) -> Dict:
        """Return summary statistics about the vector index."""
        return {
            "num_vectors": self.index.ntotal if self._index else 0,
            "dimension": self.dimension,
            "index_type": self.index_type,
            "is_trained": self._is_trained,
        }
