from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, matthews_corrcoef, recall_score


@dataclass
class ThresholdResult:
    threshold: float
    objective_j: float
    pr_auc: float
    f1: float
    recall: float
    bal_acc: float
    mcc: float
    fair_penalty: float = 0.0
    tpr_g_min: float | None = None
    tpr_g_max: float | None = None
    posrate_g_min: float | None = None
    posrate_g_max: float | None = None


def compute_metrics_at_threshold(
    y_true_bin: np.ndarray,
    y_prob_pos: np.ndarray,
    threshold: float,
) -> dict:
    y_pred = (y_prob_pos >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true_bin, y_prob_pos)),
        "f1": float(f1_score(y_true_bin, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_bin, y_pred, zero_division=0)),
        "bal_acc": float(balanced_accuracy_score(y_true_bin, y_pred)),
        "mcc": float(matthews_corrcoef(y_true_bin, y_pred)),
    }


def tune_threshold(
    y_true_bin: np.ndarray,
    y_prob_pos: np.ndarray,
    lambdas: tuple[float, float, float, float] = (0.4, 0.3, 0.3, 0.0),
    fair_penalty: float = 0.0,
    fairness_fn: Callable[[np.ndarray], dict] | None = None,
    enable_fairness: bool = False,
    target_recall: float | None = None,
    thresholds: Iterable[float] | None = None,
) -> ThresholdResult:
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.01)

    l1, l2, l3, l4 = lambdas
    pr_auc = float(average_precision_score(y_true_bin, y_prob_pos))

    best: ThresholdResult | None = None
    for t in thresholds:
        y_pred = (y_prob_pos >= t).astype(int)
        f1 = float(f1_score(y_true_bin, y_pred, zero_division=0))
        recall = float(recall_score(y_true_bin, y_pred, zero_division=0))
        bal_acc = float(balanced_accuracy_score(y_true_bin, y_pred))
        mcc = float(matthews_corrcoef(y_true_bin, y_pred))

        if target_recall is not None and recall < target_recall:
            continue

        fair_info: dict = {
            "delta_fair": float(fair_penalty),
            "tpr_g_min": None,
            "tpr_g_max": None,
            "posrate_g_min": None,
            "posrate_g_max": None,
        }
        if enable_fairness and fairness_fn is not None:
            try:
                fair_info = fairness_fn(y_pred)
            except Exception:
                fair_info = {
                    "delta_fair": 0.0,
                    "tpr_g_min": None,
                    "tpr_g_max": None,
                    "posrate_g_min": None,
                    "posrate_g_max": None,
                }

        current_fair = float(fair_info.get("delta_fair", fair_penalty))
        j = l1 * pr_auc + l2 * f1 + l3 * recall - l4 * current_fair
        current = ThresholdResult(
            threshold=float(t),
            objective_j=float(j),
            pr_auc=pr_auc,
            f1=f1,
            recall=recall,
            bal_acc=bal_acc,
            mcc=mcc,
            fair_penalty=current_fair,
            tpr_g_min=fair_info.get("tpr_g_min"),
            tpr_g_max=fair_info.get("tpr_g_max"),
            posrate_g_min=fair_info.get("posrate_g_min"),
            posrate_g_max=fair_info.get("posrate_g_max"),
        )

        if best is None or current.objective_j > best.objective_j:
            best = current

    if best is None:
        fallback_t = 0.5
        m = compute_metrics_at_threshold(y_true_bin, y_prob_pos, fallback_t)
        y_pred = (y_prob_pos >= fallback_t).astype(int)

        fair_info = {
            "delta_fair": float(fair_penalty),
            "tpr_g_min": None,
            "tpr_g_max": None,
            "posrate_g_min": None,
            "posrate_g_max": None,
        }
        if enable_fairness and fairness_fn is not None:
            try:
                fair_info = fairness_fn(y_pred)
            except Exception:
                pass

        current_fair = float(fair_info.get("delta_fair", fair_penalty))
        best = ThresholdResult(
            threshold=fallback_t,
            objective_j=float(l1 * m["pr_auc"] + l2 * m["f1"] + l3 * m["recall"] - l4 * current_fair),
            pr_auc=m["pr_auc"],
            f1=m["f1"],
            recall=m["recall"],
            bal_acc=m["bal_acc"],
            mcc=m["mcc"],
            fair_penalty=current_fair,
            tpr_g_min=fair_info.get("tpr_g_min"),
            tpr_g_max=fair_info.get("tpr_g_max"),
            posrate_g_min=fair_info.get("posrate_g_min"),
            posrate_g_max=fair_info.get("posrate_g_max"),
        )

    return best
