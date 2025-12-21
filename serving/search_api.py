"""
NeuralRank — FastAPI Serving Layer

Exposes the multi-stage search pipeline as a RESTful API with endpoints
for querying, document indexing, health checks, and Prometheus-compatible
metrics export.
"""

import logging
import time
from typing import Dict, List, Optional, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from serving.search_pipeline import SearchPipeline, SearchRequest, SearchResponse

logger = logging.getLogger(__name__)


class SearchQuery(BaseModel):
    """Incoming search request with optional personalization fields."""

    q: str = Field(..., min_length=1, max_length=256)
    top_k: int = Field(default=10, ge=1, le=100)
    page: int = Field(default=1, ge=1)
    search_type: str = Field(default="hybrid", pattern="^(bm25|ann|hybrid)$")
    rerank: bool = True
    explain: bool = False
    user_id: Optional[str] = None
    device: Optional[str] = None
    location: Optional[str] = None


class SearchResultItem(BaseModel):
    """Single ranked document returned to the caller."""

    doc_id: int
    score: float
    title: str
    body: str
    metadata: Dict[str, Any]
    features: Dict[str, float] = {}
    ranking_position: int


class SearchResponseModel(BaseModel):
    """Aggregate response containing ranked results and query analysis."""

    results: List[SearchResultItem]
    total_hits: int
    query: str
    intent: str
    intent_confidence: float
    entities: Dict[str, str]
    search_time_ms: float
    breakdown: Dict[str, float]
    page: int
    top_k: int


class IndexDocumentRequest(BaseModel):
    """Payload for adding a single document to the index."""

    doc_id: int
    title: str
    body: str
    keywords: Optional[str] = ""
    metadata: Optional[Dict[str, Any]] = {}
    embedding: Optional[List[float]] = None


class HealthResponse(BaseModel):
    """Service health snapshot returned by the /health endpoint."""

    status: str
    index_size: int
    vector_index_size: int
    ltr_loaded: bool
    reranker_loaded: bool
    uptime_seconds: float


pipeline: Optional[SearchPipeline] = None
start_time = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the search pipeline on application startup."""
    global pipeline
    pipeline = SearchPipeline({})
    logger.info("NeuralRank pipeline initialized")
    yield


app = FastAPI(
    title="NeuralRank Search API",
    description="Multi-stage intelligent search engine with Learning-to-Rank and neural reranking",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health():
    """Return current health status and component readiness."""
    global pipeline, start_time
    if pipeline is None:
        raise HTTPException(503)
    return HealthResponse(
        status="healthy",
        index_size=len(pipeline.inverted_index.doc_store),
        vector_index_size=pipeline.vector_index.index.ntotal if pipeline.vector_index._index else 0,
        ltr_loaded=pipeline.ltr_model.is_trained,
        reranker_loaded=True,
        uptime_seconds=time.time() - start_time,
    )


@app.post("/search", response_model=SearchResponseModel)
async def search(query: SearchQuery):
    """Execute a multi-stage search and return ranked results."""
    global pipeline
    if pipeline is None:
        raise HTTPException(503, "Pipeline not initialized")

    try:
        user_context = {}
        if query.user_id:
            user_context["user_id"] = query.user_id
        if query.device:
            user_context["device"] = {"type": query.device}
        if query.location:
            user_context["location"] = {"relevance": 0.5}

        request = SearchRequest(
            query=query.q,
            top_k=query.top_k,
            page=query.page,
            search_type=query.search_type,
            rerank=query.rerank,
            explain=query.explain,
            user_context=user_context,
        )

        response: SearchResponse = pipeline.search(request)

        return SearchResponseModel(
            results=[
                SearchResultItem(
                    doc_id=r.doc_id,
                    score=r.score,
                    title=r.title,
                    body=r.body,
                    metadata=r.metadata,
                    features=r.features,
                    ranking_position=r.ranking_position,
                )
                for r in response.results
            ],
            total_hits=response.total_hits,
            query=response.query_intent.query,
            intent=response.query_intent.intent,
            intent_confidence=response.query_intent.confidence,
            entities=response.query_intent.entities,
            search_time_ms=response.search_time_ms,
            breakdown=response.breakdown,
            page=response.page,
            top_k=response.top_k,
        )

    except Exception as e:
        logger.exception("Search request failed")
        raise HTTPException(500, f"Search error: {str(e)}")


@app.get("/search")
async def search_get(
    q: str = Query(..., min_length=1),
    top_k: int = Query(10, ge=1, le=100),
    page: int = Query(1, ge=1),
    search_type: str = Query("hybrid"),
    rerank: bool = Query(True),
):
    """GET convenience endpoint — delegates to the POST handler."""
    query = SearchQuery(q=q, top_k=top_k, page=page, search_type=search_type, rerank=rerank)
    return await search(query)


@app.post("/index")
async def index_document(doc: IndexDocumentRequest):
    """Add a single document to the inverted and vector indices."""
    global pipeline
    if pipeline is None:
        raise HTTPException(503)
    try:
        fields = {"title": doc.title, "body": doc.body, "keywords": doc.keywords or ""}
        pipeline.index_document(doc.doc_id, fields, doc.metadata, doc.embedding)
        return {"status": "indexed", "doc_id": doc.doc_id}
    except Exception as e:
        raise HTTPException(500, f"Indexing failed: {e}")


@app.post("/index/batch")
async def batch_index(docs: List[IndexDocumentRequest]):
    """Atomically index a batch of documents."""
    global pipeline
    if pipeline is None:
        raise HTTPException(503)
    indexed = 0
    errors = 0
    for doc in docs:
        try:
            fields = {"title": doc.title, "body": doc.body, "keywords": doc.keywords or ""}
            pipeline.index_document(doc.doc_id, fields, doc.metadata, doc.embedding)
            indexed += 1
        except Exception:
            errors += 1
    return {"indexed": indexed, "errors": errors}


@app.get("/doc/{doc_id}")
async def get_document(doc_id: int):
    """Retrieve a single document by its ID."""
    global pipeline
    if pipeline is None:
        raise HTTPException(503)
    doc = pipeline.inverted_index.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "Document not found")
    return {
        "doc_id": doc.doc_id,
        "fields": doc.fields,
        "metadata": doc.metadata,
        "timestamp": doc.timestamp,
    }


@app.get("/stats")
async def stats():
    """Return index and model statistics."""
    global pipeline
    if pipeline is None:
        return {"status": "not_initialized"}
    return {
        "index": pipeline.inverted_index.get_collection_stats(),
        "vector_index": pipeline.vector_index.get_stats(),
        "ltr_trained": pipeline.ltr_model.is_trained,
    }


@app.get("/metrics", response_class=HTMLResponse)
async def prometheus_metrics():
    """Expose Prometheus-compatible metrics for scraping."""
    global pipeline, start_time
    metrics = []
    if pipeline:
        stats = pipeline.inverted_index.get_collection_stats()
        metrics.append("# HELP neuralrank_index_documents Total indexed documents")
        metrics.append("# TYPE neuralrank_index_documents gauge")
        metrics.append(f"neuralrank_index_documents {stats['num_documents']}")
        metrics.append("# HELP neuralrank_index_terms Unique terms in index")
        metrics.append("# TYPE neuralrank_index_terms gauge")
        metrics.append(f"neuralrank_index_terms {stats['unique_terms']}")
        metrics.append("# HELP neuralrank_up Service uptime in seconds")
        metrics.append("# TYPE neuralrank_up gauge")
        metrics.append(f"neuralrank_up {(time.time() - start_time)}")
    return HTMLResponse(content="\n".join(metrics), media_type="text/plain")


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Attach latency header to every response for observability."""
    start = time.time()
    response = await call_next(request)
    response.headers["X-NeuralRank-Latency-Ms"] = str(round((time.time() - start) * 1000, 2))
    return response
