from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier


def get_candidate_models(random_state: int = 42) -> dict:
    models = {
        "LogReg": LogisticRegression(max_iter=2000, n_jobs=None),
        "LogReg_balanced": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=250,
            random_state=random_state,
            n_jobs=-1,
        ),
        "DecisionTree": DecisionTreeClassifier(random_state=random_state),
        "GaussianNB": GaussianNB(),
        "HistGB": HistGradientBoostingClassifier(random_state=random_state),
        "LinearSVC_cal": CalibratedClassifierCV(
            estimator=LinearSVC(random_state=random_state),
            method="sigmoid",
            cv=3,
        ),
        "SVC_rbf_cal": CalibratedClassifierCV(
            estimator=SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state),
            method="sigmoid",
            cv=3,
        ),
    }

    try:
        from lightgbm import LGBMClassifier  # type: ignore

        models["LightGBM"] = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            random_state=random_state,
            verbose=-1,
        )
    except Exception:
        pass

    return models
