"""
NeuralRank — LTR Training Pipeline

Trains a Learning-to-Rank model (LightGBM LambdaRank) on either the
MSLR-WEB30K dataset or synthetic data, evaluates standard IR metrics,
and saves the model artifact to disk.
"""

import logging
import sys
import yaml
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ranking.features.feature_extractor import RankingFeatureExtractor
from ranking.ltr.ltr_model import LearningToRankModel
from evaluation.rank_metrics import RankingMetrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_mslr_dataset(path: str):
    """Load and parse the MSLR-WEB30K Learning-to-Rank dataset."""
    logger.info(f"Loading MSLR-WEB30K dataset from {path}")
    df = pd.read_csv(path, sep="\\s+", header=None)
    n_features = len(df.columns) - 4

    feature_cols = list(range(1, n_features + 1))
    df.columns = ["relevance", "qid"] + [f"f{i}" for i in feature_cols] + ["comment"]

    y = df["relevance"].values.astype(np.float32)
    qids = df["qid"].values
    X = df[[f"f{i}" for i in feature_cols]].values.astype(np.float32)

    unique_qids = np.unique(qids)
    qid_map = {qid: idx for idx, qid in enumerate(unique_qids)}
    qid_numeric = np.array([qid_map[qid] for qid in qids])

    logger.info(f"Loaded {len(df)} samples, {n_features} features, {len(unique_qids)} queries")

    with open("data/feature_names.txt", "w") as f:
        for i in range(n_features):
            f.write(f"feature_{i+1}\n")

    return X, y, qid_numeric


def generate_synthetic_data(n_queries=500, n_docs_per_query=20, n_features=45):
    """Generate synthetic LTR training data for development and testing."""
    logger.info(f"Generating synthetic LTR data: {n_queries} queries, {n_docs_per_query} docs/query")
    X_list, y_list, qid_list = [], [], []

    for qid in range(n_queries):
        n_docs = np.random.randint(5, n_docs_per_query + 1)
        X_q = np.random.randn(n_docs, n_features).astype(np.float32)
        y_q = np.random.randint(0, 5, size=n_docs).astype(np.float32)

        X_list.append(X_q)
        y_list.append(y_q)
        qid_list.append(np.full(n_docs, qid, dtype=np.int32))

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    qids = np.concatenate(qid_list)

    logger.info(f"Generated {len(X)} samples, {n_features} features, {n_queries} queries")
    return X, y, qids


def main():
    config_path = Path("config/search_config.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    ltr_config = config["ranking"]["ltr"]
    data_path = ltr_config.get("data_path", "")

    if data_path and Path(data_path).exists():
        X, y, qids = load_mslr_dataset(data_path)
    else:
        logger.info("No real dataset found, using synthetic data")
        X, y, qids = generate_synthetic_data()

    n_features = X.shape[1]
    ltr_config["num_features"] = n_features

    model = LearningToRankModel(config)

    logger.info("Starting LTR model training...")
    model.train(X, y, qids)

    save_path = ltr_config.get("model_path", "models/ltr_model.txt")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(save_path)
    logger.info(f"Model saved to {save_path}")

    metrics_calc = RankingMetrics(config)
    eval_results = metrics_calc.evaluate(y, model.predict(X, qids), qids)
    logger.info(f"Evaluation results: {eval_results}")

    print("\n╔══════════════════════════════════════╗")
    print("║   NeuralRank — LTR Training Done     ║")
    print("╚══════════════════════════════════════╝")
    print(f"  Model saved : {save_path}")
    print(f"  Metrics     : {eval_results}")


if __name__ == "__main__":
    main()
