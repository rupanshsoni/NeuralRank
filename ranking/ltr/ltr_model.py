"""
NeuralRank — Learning-to-Rank Model

Wraps LightGBM (LambdaRank) and XGBoost ranking models behind a unified
API for training, inference, serialization, and feature-importance analysis.
"""

import logging
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class LTRDataset:
    """
    Structured dataset for Learning-to-Rank: feature matrix, relevance
    labels, and query-group identifiers.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, qids: np.ndarray, feature_names: List[str] = None):
        self.X = X
        self.y = y
        self.qids = qids
        self.feature_names = feature_names or [f"f{i}" for i in range(X.shape[1])]
        self.num_features = X.shape[1]

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, feature_cols: List[str],
                       label_col: str = "relevance", qid_col: str = "qid") -> "LTRDataset":
        """Construct an LTRDataset from a pandas DataFrame."""
        return cls(
            X=df[feature_cols].values,
            y=df[label_col].values,
            qids=df[qid_col].values,
            feature_names=feature_cols,
        )

    def get_group(self) -> List[int]:
        """Return query-group sizes required by LightGBM/XGBoost."""
        unique_qids, counts = np.unique(self.qids, return_counts=True)
        return counts.tolist()

    def split_by_qid(self, test_ratio: float = 0.2, random_state: int = 42):
        """Split the dataset by query ID to avoid data leakage."""
        unique_qids = np.unique(self.qids)
        np.random.seed(random_state)
        np.random.shuffle(unique_qids)
        n_test = max(1, int(len(unique_qids) * test_ratio))
        test_qids = set(unique_qids[:n_test])
        train_qids = set(unique_qids[n_test:])

        train_mask = np.array([q in train_qids for q in self.qids])
        test_mask = np.array([q in test_qids for q in self.qids])

        train = LTRDataset(self.X[train_mask], self.y[train_mask], self.qids[train_mask], self.feature_names)
        test = LTRDataset(self.X[test_mask], self.y[test_mask], self.qids[test_mask], self.feature_names)
        return train, test


class LearningToRankModel:
    """
    Unified LTR model supporting LightGBM LambdaRank and XGBoost
    rank:ndcg objectives.
    """

    def __init__(self, config: dict):
        self.config = config
        self.ltr_config = config["ranking"]["ltr"]
        self.model_type = self.ltr_config.get("model_type", "lightgbm")
        self.model = None
        self.feature_names: List[str] = []
        self._is_trained = False

    def train(self, dataset: LTRDataset, val_dataset: Optional[LTRDataset] = None) -> Dict[str, float]:
        """Train the ranking model on the provided dataset."""
        self.feature_names = dataset.feature_names

        if self.model_type == "lightgbm":
            metrics = self._train_lightgbm(dataset, val_dataset)
        elif self.model_type == "xgboost":
            metrics = self._train_xgboost(dataset, val_dataset)
        else:
            raise ValueError(f"Unknown LTR model type: {self.model_type}")

        self._is_trained = True
        return metrics

    def _train_lightgbm(self, dataset: LTRDataset, val_dataset: Optional[LTRDataset]) -> Dict[str, float]:
        """Train a LightGBM LambdaRank model."""
        import lightgbm as lgb
        group = dataset.get_group()
        train_data = lgb.Dataset(dataset.X, label=dataset.y, group=group)

        params = {
            "objective": self.ltr_config.get("objective", "lambdarank"),
            "metric": self.ltr_config.get("metric", "ndcg"),
            "ndcg_eval_at": self.ltr_config.get("ndcg_eval_at", [5, 10]),
            "num_leaves": self.ltr_config.get("num_leaves", 127),
            "learning_rate": self.ltr_config.get("learning_rate", 0.05),
            "verbose": -1,
        }

        evals_result = {}
        valid_sets = [train_data]

        if val_dataset:
            val_group = val_dataset.get_group()
            val_data = lgb.Dataset(val_dataset.X, label=val_dataset.y, group=val_group, reference=train_data)
            valid_sets.append(val_data)

        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=self.ltr_config.get("n_estimators", 1000),
            valid_sets=valid_sets,
            callbacks=[
                lgb.early_stopping(self.ltr_config.get("early_stopping_rounds", 50)),
                lgb.record_evaluation(evals_result),
            ],
        )

        metrics = {}
        for dataset_name, eval_metrics in evals_result.items():
            for metric_name, values in eval_metrics.items():
                metrics[f"{dataset_name}_{metric_name}"] = values[-1]

        logger.info(f"LightGBM LambdaRank training complete: {metrics}")
        return metrics

    def _train_xgboost(self, dataset: LTRDataset, val_dataset: Optional[LTRDataset]) -> Dict[str, float]:
        """Train an XGBoost ranking model."""
        import xgboost as xgb
        group = dataset.get_group()
        train_data = xgb.DMatrix(dataset.X, label=dataset.y)
        train_data.set_group(group)

        params = {
            "objective": "rank:ndcg",
            "eval_metric": "ndcg",
            "learning_rate": self.ltr_config.get("learning_rate", 0.05),
            "max_depth": self.ltr_config.get("num_leaves", 127) // 10,
            "verbosity": 0,
        }

        evals = [(train_data, "train")]
        if val_dataset:
            val_data = xgb.DMatrix(val_dataset.X, label=val_dataset.y)
            val_data.set_group(val_dataset.get_group())
            evals.append((val_data, "val"))

        self.model = xgb.train(
            params,
            train_data,
            num_boost_round=self.ltr_config.get("n_estimators", 1000),
            evals=evals,
            early_stopping_rounds=self.ltr_config.get("early_stopping_rounds", 50),
            verbose_eval=False,
        )

        return {"best_ntree_limit": self.model.best_ntree_limit}

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Score documents using the trained model."""
        if self.model is None:
            raise RuntimeError("Model not trained")
        if self.model_type == "lightgbm":
            return self.model.predict(X)
        elif self.model_type == "xgboost":
            import xgboost as xgb
            return self.model.predict(xgb.DMatrix(X))
        return np.zeros(X.shape[0])

    def rank(self, doc_ids: List[int], features: np.ndarray) -> List[Tuple[int, float]]:
        """Score and sort documents by predicted relevance."""
        scores = self.predict(features)
        return sorted(zip(doc_ids, scores), key=lambda x: -x[1])

    def save(self, path: str):
        """Persist the model and its metadata to disk."""
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        if self.model_type == "lightgbm":
            self.model.save_model(str(path_obj))
        elif self.model_type == "xgboost":
            self.model.save_model(str(path_obj))
        import json
        meta = {"feature_names": self.feature_names, "model_type": self.model_type}
        with open(path_obj.parent / "ltr_meta.json", "w") as f:
            json.dump(meta, f)
        logger.info(f"LTR model saved to {path}")

    def load(self, path: str):
        """Load a previously saved model from disk."""
        path_obj = Path(path)
        import json
        with open(path_obj.parent / "ltr_meta.json") as f:
            meta = json.load(f)
        self.feature_names = meta.get("feature_names", [])
        self.model_type = meta.get("model_type", self.model_type)

        if self.model_type == "lightgbm":
            import lightgbm as lgb
            self.model = lgb.Booster(model_file=str(path_obj))
        elif self.model_type == "xgboost":
            import xgboost as xgb
            self.model = xgb.Booster()
            self.model.load_model(str(path_obj))

        self._is_trained = True
        logger.info(f"LTR model loaded from {path}")

    @property
    def is_trained(self) -> bool:
        return self._is_trained

    def get_feature_importance(self) -> pd.DataFrame:
        """Return a DataFrame of feature names sorted by importance (gain)."""
        if self.model_type == "lightgbm":
            importance = self.model.feature_importance(importance_type="gain")
        elif self.model_type == "xgboost":
            import xgboost as xgb
            score_dict = self.model.get_score(importance_type="gain")
            importance = np.zeros(len(self.feature_names))
            for key, val in score_dict.items():
                idx = int(key.replace("f", ""))
                if idx < len(importance):
                    importance[idx] = val
        else:
            return pd.DataFrame()

        return pd.DataFrame({
            "feature": self.feature_names,
            "importance": importance,
        }).sort_values("importance", ascending=False)
