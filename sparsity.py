from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

try:
    from .preprocess import build_preprocessor
except ImportError:
    from preprocess import build_preprocessor


def compute_sparsity_indicators(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    minority_label,
) -> dict:
    y = y_train.reset_index(drop=True)
    X = X_train.reset_index(drop=True)

    minority_mask = y == minority_label
    minority_count = int(minority_mask.sum())
    majority_count = int((~minority_mask).sum())
    minority_prop = minority_count / max(len(y), 1)

    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    minority_feature_dim = len(numeric_cols)

    knn_mean = np.nan
    knn_median = np.nan
    knn_p90 = np.nan

    if minority_count >= 2 and len(numeric_cols) > 0:
        X_num_min = X.loc[minority_mask, numeric_cols].copy()
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        Xm = num_pipe.fit_transform(X_num_min)

        k = min(5, minority_count - 1)
        if k >= 1:
            nn = NearestNeighbors(n_neighbors=k + 1)
            nn.fit(Xm)
            distances, _ = nn.kneighbors(Xm)
            # exclude self-distance at index 0
            mean_k = distances[:, 1:].mean(axis=1)
            knn_mean = float(np.mean(mean_k))
            knn_median = float(np.median(mean_k))
            knn_p90 = float(np.percentile(mean_k, 90))

    train_sep_auc = np.nan
    try:
        pre = build_preprocessor(X)
        Xp = pre.fit_transform(X)
        if hasattr(Xp, "toarray"):
            Xp = Xp.toarray()
        y_bin = (y == minority_label).astype(int).to_numpy()
        clf = LogisticRegression(max_iter=1500)
        clf.fit(Xp, y_bin)
        if hasattr(clf, "predict_proba"):
            p = clf.predict_proba(Xp)[:, 1]
        else:
            scores = clf.decision_function(Xp)
            p = 1.0 / (1.0 + np.exp(-scores))
        train_sep_auc = float(roc_auc_score(y_bin, p))
    except Exception:
        train_sep_auc = np.nan

    return {
        "sparse_minority_count": minority_count,
        "sparse_majority_count": majority_count,
        "sparse_minority_prop": minority_prop,
        "sparse_minority_feature_dim": minority_feature_dim,
        "sparse_minority_knn_mean": knn_mean,
        "sparse_minority_knn_median": knn_median,
        "sparse_minority_knn_p90": knn_p90,
        "train_sep_auc": train_sep_auc,
    }
