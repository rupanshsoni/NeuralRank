# NeuralRank — Intelligent Search & Ranking Engine
# Multi-stage search pipeline with LTR, neural reranking, and hybrid retrieval

FROM python:3.9-slim

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN python -c "from ranking.reranking.neural_reranker import RerankerFactory; RerankerFactory.create('cross-encoder', {}).model; print('Models cached')"

EXPOSE 8000

CMD ["uvicorn", "serving.search_api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
