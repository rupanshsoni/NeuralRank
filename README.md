# NeuralRank

**An intelligent, multi-stage search and ranking engine** built for production workloads. NeuralRank combines classical information retrieval with modern deep-learning techniques to deliver highly relevant search results at scale.

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104-009688.svg)](https://fastapi.tiangolo.com)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.1-00BFFF.svg)](https://lightgbm.readthedocs.io/)
[![FAISS](https://img.shields.io/badge/FAISS-1.7-FF6F00.svg)](https://github.com/facebookresearch/faiss)
[![Transformers](https://img.shields.io/badge/🤗_Transformers-4.36-FFD700.svg)](https://huggingface.co/docs/transformers)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Why NeuralRank?

Most search systems use a single retrieval strategy. NeuralRank implements a **full six-stage pipeline** — from query understanding through neural reranking — so that every query benefits from both lexical precision and semantic recall.

| Stage | What it does | Key tech |
|-------|-------------|----------|
| **Query Understanding** | Classifies intent, extracts entities, expands synonyms | Rule-based classifier, regex / spaCy NER |
| **BM25 Retrieval** | Keyword-based candidate retrieval | Custom inverted index (Okapi BM25) |
| **ANN Retrieval** | Semantic vector search | FAISS IVF-PQ, Sentence-BERT (`all-MiniLM-L6-v2`) |
| **Hybrid Fusion** | Merges sparse + dense candidates | Reciprocal Rank Fusion (RRF) |
| **Learning-to-Rank** | Pointwise re-scoring with 20+ features | LightGBM LambdaRank |
| **Neural Reranking** | Fine-grained relevance via cross-encoder | `cross-encoder/ms-marco-MiniLM-L6-v2` |

Additional infrastructure:
- **Caching** — Redis or in-memory with TTL-based expiration
- **Monitoring** — Prometheus-compatible `/metrics` endpoint
- **Deployment** — Dockerfile + full Kubernetes manifests (Deployment, HPA, Ingress, PVC)

---

## Architecture

```
User Query
    │
    ▼
┌────────────────────┐
│  Query Processor    │  intent classification, NER, expansion
└────────┬───────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌────────┐ ┌────────┐
│  BM25  │ │  ANN   │  parallel retrieval
└───┬────┘ └───┬────┘
    └────┬─────┘
         ▼
┌────────────────────┐
│  Hybrid Fusion     │  RRF / weighted merge
└────────┬───────────┘
         ▼
┌────────────────────┐
│  Feature Extractor  │  relevance, popularity, freshness, user signals
└────────┬───────────┘
         ▼
┌────────────────────┐
│  LTR Ranker        │  LightGBM LambdaRank
└────────┬───────────┘
         ▼
┌────────────────────┐
│  Neural Reranker   │  cross-encoder (MS MARCO MiniLM)
└────────┬───────────┘
         ▼
    Ranked Results
```

---

## Quick Start

### Prerequisites

- Python 3.9+
- (Optional) Redis for distributed caching

### Install

```bash
pip install -r requirements.txt
```

### Run the API

```bash
uvicorn serving.search_api:app --host 0.0.0.0 --port 8000 --reload
```

The interactive docs will be available at [http://localhost:8000/docs](http://localhost:8000/docs).

---

## API Reference

### Index a document

```bash
curl -X POST http://localhost:8000/index \
  -H "Content-Type: application/json" \
  -d '{"doc_id": 1, "title": "Python tutorials", "body": "Learn Python programming"}'
```

### Batch index

```bash
curl -X POST http://localhost:8000/index/batch \
  -H "Content-Type: application/json" \
  -d '[{"doc_id": 1, "title": "Doc 1", "body": "Content 1"},
       {"doc_id": 2, "title": "Doc 2", "body": "Content 2"}]'
```

### Search

```bash
# GET (convenience)
curl "http://localhost:8000/search?q=python+tutorial&top_k=5"

# POST (full options)
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"q": "python tutorial", "top_k": 5, "search_type": "hybrid", "rerank": true}'
```

### Health check

```bash
curl http://localhost:8000/health
```

### Prometheus metrics

```bash
curl http://localhost:8000/metrics
```

---

## Training the LTR Model

```bash
python scripts/train_ltr.py
```

This will:
1. Load the MSLR-WEB30K dataset (if available at the configured path), or generate synthetic training data.
2. Train a LightGBM LambdaRank model.
3. Evaluate NDCG, MAP, Recall, and MRR at multiple cut-offs.
4. Save the model to `models/ltr_model.txt`.

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| NDCG@k | Normalized Discounted Cumulative Gain |
| MAP@k | Mean Average Precision |
| Recall@k | Fraction of relevant docs retrieved |
| Precision@k | Fraction of retrieved docs that are relevant |
| MRR@k | Mean Reciprocal Rank |

---

## Deployment

### Docker

```bash
docker build -t neuralrank .
docker run -p 8000:8000 neuralrank
```

### Kubernetes

```bash
kubectl create namespace search
kubectl apply -f k8s/
```

The K8s manifests include:
- **Deployment** — 3 replicas with rolling updates
- **HPA** — Auto-scales to 20 pods based on CPU, memory, and QPS
- **Ingress** — TLS termination via cert-manager
- **PVC** — 10 Gi for models, 50 Gi for index data
- **ConfigMap** — Externalised pipeline configuration

---

## Configuration

All pipeline parameters live in [`config/search_config.yaml`](config/search_config.yaml):

- **Retrieval** — BM25 k1/b, ANN nprobe/ef_search, RRF k and weights
- **Ranking** — LTR hyperparameters, reranker model, feature groups
- **Query** — Intent labels, stopwords, synonym expansion
- **Caching** — Backend type, TTL, size limits
- **Evaluation** — Metric list and cut-offs

---

## Project Layout

```
neuralrank/
├── indexing/          # Inverted index + FAISS vector index
├── retrieval/         # BM25, ANN, Hybrid retrievers
├── query/             # Intent classifier, entity extraction, expansion
├── ranking/           # Feature extraction, LTR, neural reranker
├── serving/           # FastAPI app + search pipeline orchestrator
├── evaluation/        # NDCG, MAP, MRR, Recall metrics
├── caching/           # Redis / in-memory result cache
├── scripts/           # LTR training pipeline
├── k8s/               # Kubernetes manifests
├── config/            # YAML configuration
└── tests/             # Unit tests
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
