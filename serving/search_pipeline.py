"""
NeuralRank — Search Pipeline Orchestrator

Coordinates the full multi-stage search flow: query understanding → retrieval
(BM25 / ANN / hybrid) → feature extraction → LTR ranking → neural reranking
→ result formatting.
"""

import logging
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

import numpy as np

from indexing.inverted_index.inverted_index import InvertedIndex
from indexing.vector_index.vector_indexer import FAISSVectorIndex, EmbeddingEncoder
from retrieval.retriever import BM25Retriever, ANNRetriever, HybridRetriever, RetrievalResult
from ranking.features.feature_extractor import RankingFeatureExtractor
from ranking.ltr.ltr_model import LearningToRankModel
from ranking.reranking.neural_reranker import RerankerFactory
from query.understanding.query_understanding import QueryProcessor, QueryIntent

logger = logging.getLogger(__name__)


@dataclass
class SearchRequest:
    """Encapsulates all parameters for a single search invocation."""

    query: str
    top_k: int = 10
    page: int = 1
    user_context: Optional[Dict] = None
    filters: Optional[Dict] = None
    search_type: str = "hybrid"  # bm25, ann, hybrid
    rerank: bool = True
    explain: bool = False
    timeout_ms: int = 200


@dataclass
class SearchResult:
    """A single ranked document with score and optional feature breakdown."""

    doc_id: int
    score: float
    title: str
    body: str
    metadata: Dict = field(default_factory=dict)
    features: Dict[str, float] = field(default_factory=dict)
    ranking_position: int = 0


@dataclass
class SearchResponse:
    """Complete response envelope returned by the pipeline."""

    results: List[SearchResult]
    total_hits: int
    query_intent: QueryIntent
    search_time_ms: float
    breakdown: Dict[str, float] = field(default_factory=dict)
    page: int = 1
    top_k: int = 10


class SearchPipeline:
    """
    End-to-end search pipeline that wires together every stage from
    query understanding through final result formatting.
    """

    def __init__(self, config: dict):
        self.config = config
        self.inverted_index = InvertedIndex(config)
        self.encoder = EmbeddingEncoder()
        self.vector_index = FAISSVectorIndex(config)
        self.bm25_retriever = BM25Retriever(config, self.inverted_index)
        self.ann_retriever = ANNRetriever(config, self.vector_index, self.encoder)
        self.hybrid_retriever = HybridRetriever(config, self.bm25_retriever, self.ann_retriever)
        self.feature_extractor = RankingFeatureExtractor(config)
        self.ltr_model = LearningToRankModel(config)
        self.reranker = RerankerFactory.create(
            config["ranking"]["reranking"].get("model", "cross-encoder"), config
        )
        self.query_processor = QueryProcessor(config)

    def search(self, request: SearchRequest) -> SearchResponse:
        """Run the full retrieval → ranking → reranking pipeline."""
        start = time.time()
        timings = {}

        # Stage 1 — Query understanding
        t0 = time.time()
        query_intent = self.query_processor.process(request.query)
        timings["query_understanding"] = (time.time() - t0) * 1000

        # Stage 2 — Retrieval
        t0 = time.time()
        if request.search_type == "bm25":
            retrieval_results = self.bm25_retriever.search(request.query, top_k=request.top_k * 10)
        elif request.search_type == "ann":
            retrieval_results = self.ann_retriever.search(request.query, top_k=request.top_k * 10)
        else:
            retrieval_results = self.hybrid_retriever.search(request.query, top_k=request.top_k * 10)
        timings["retrieval"] = (time.time() - t0) * 1000

        if not retrieval_results:
            return SearchResponse(
                results=[], total_hits=0, query_intent=query_intent,
                search_time_ms=(time.time() - start) * 1000, breakdown=timings,
            )

        # Stage 3 — Feature extraction
        t0 = time.time()
        user_context = request.user_context or {}
        for result in retrieval_results:
            feats = self.feature_extractor.extract(request.query, result, user_context)
            result.features = feats
        timings["feature_extraction"] = (time.time() - t0) * 1000

        # Stage 4 — Learning-to-Rank scoring
        t0 = time.time()
        if self.ltr_model.is_trained:
            doc_ids = [r.doc_id for r in retrieval_results]
            feature_matrix = np.array([list(r.features.values()) for r in retrieval_results])
            ranked = self.ltr_model.rank(doc_ids, feature_matrix)
            doc_score_map = dict(ranked)
            for result in retrieval_results:
                result.score = doc_score_map.get(result.doc_id, result.score)
            retrieval_results.sort(key=lambda r: -r.score)
        timings["ltr_ranking"] = (time.time() - t0) * 1000

        # Stage 5 — Neural reranking
        t0 = time.time()
        if request.rerank and self.reranker:
            candidates = []
            for r in retrieval_results[:50]:
                doc = r.document
                doc_text = (doc.fields.get("title", "") + " " + doc.fields.get("body", "")) if doc else ""
                candidates.append((r.doc_id, doc_text, r.score))

            reranked = self.reranker.rerank(request.query, candidates)
            rerank_score_map = dict(reranked)
            for result in retrieval_results:
                if result.doc_id in rerank_score_map:
                    result.score = rerank_score_map[result.doc_id]
            retrieval_results.sort(key=lambda r: -r.score)
        timings["reranking"] = (time.time() - t0) * 1000

        # Stage 6 — Pagination and response formatting
        t0 = time.time()
        start_idx = (request.page - 1) * request.top_k
        end_idx = start_idx + request.top_k
        page_results = retrieval_results[start_idx:end_idx]

        search_results = []
        for pos, result in enumerate(page_results):
            doc = result.document
            search_results.append(SearchResult(
                doc_id=result.doc_id,
                score=float(result.score),
                title=doc.fields.get("title", "") if doc else "",
                body=doc.fields.get("body", "")[:500] if doc else "",
                metadata=doc.metadata if doc else {},
                features=result.features if request.explain else {},
                ranking_position=start_idx + pos + 1,
            ))
        timings["formatting"] = (time.time() - t0) * 1000

        total_time = (time.time() - start) * 1000
        logger.info(
            f"Query '{request.query}' → {len(search_results)} results "
            f"in {total_time:.1f}ms"
        )

        return SearchResponse(
            results=search_results,
            total_hits=len(retrieval_results),
            query_intent=query_intent,
            search_time_ms=total_time,
            breakdown=timings,
            page=request.page,
            top_k=request.top_k,
        )

    def index_document(self, doc_id: int, fields: Dict[str, str], metadata: Dict = None,
                       vector: List[float] = None, timestamp: float = None):
        """Add a document to both the inverted index and (optionally) the vector index."""
        from indexing.inverted_index.inverted_index import Document
        import time

        doc = Document(
            doc_id=doc_id,
            fields=fields,
            metadata=metadata or {},
            vector=vector,
            timestamp=timestamp or time.time(),
        )
        self.inverted_index.add_document(doc)

        if vector:
            self.vector_index.add_embeddings([doc_id], np.array([vector]))

    def build_vector_index(self, texts: List[str], doc_ids: List[int]):
        """Encode a list of texts and add them to the FAISS vector index."""
        embeddings = self.encoder.encode(texts)
        self.vector_index.add_embeddings(doc_ids, embeddings)
