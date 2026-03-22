from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def load_sensitive_lookup(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def resolve_sensitive_spec(dataset_id: str, lookup: dict) -> dict | None:
    if dataset_id in lookup and isinstance(lookup[dataset_id], dict):
        return lookup[dataset_id]
    return None


def extract_sensitive_attribute(df_raw: pd.DataFrame, spec: dict) -> pd.Series:
    col = spec.get("column")
    if col is None:
        raise ValueError("Sensitive spec missing 'column'")
    if col not in df_raw.columns:
        raise KeyError(f"Sensitive column '{col}' not found in dataframe")
    return df_raw[col].copy()


def _mapping_to_str_keys(mapping: dict | None) -> dict[str, Any] | None:
    if mapping is None:
        return None
    return {str(k): v for k, v in mapping.items()}


def _safe_mode(s: pd.Series):
    m = s.mode(dropna=True)
    if len(m) == 0:
        return None
    return m.iloc[0]


def build_sensitive_groups(
    s_train_raw: pd.Series,
    spec: dict,
) -> tuple[pd.Series, str]:
    stype = str(spec.get("type", "categorical")).lower()
    missing_policy = str(spec.get("missing_policy", "drop")).lower()
    column = spec.get("column", s_train_raw.name or "unknown")

    mapping = _mapping_to_str_keys(spec.get("mapping"))
    s = s_train_raw.copy()

    if stype == "numeric":
        v = pd.to_numeric(s, errors="coerce")
        numeric_binning = spec.get("numeric_binning", {}) or {}
        method = str(numeric_binning.get("method", "median"))

        if method == "median":
            threshold = float(np.nanmedian(v.to_numpy(dtype=float)))
        else:
            # default to median for unsupported methods
            threshold = float(np.nanmedian(v.to_numpy(dtype=float)))
            method = "median"

        groups = (v >= threshold).astype(float)  # 1 if >= threshold else 0
        groups[v.isna()] = np.nan

        impute_value = None
        if missing_policy == "impute_mode":
            impute_value = _safe_mode(groups.dropna())
            groups = groups.fillna(impute_value)
        elif missing_policy == "as_own_group":
            groups = groups.fillna("MISSING")

        rule = {
            "kind": "numeric_split",
            "column": column,
            "method": method,
            "threshold": threshold,
            "mapping": None,
            "missing_policy": missing_policy,
            "impute_value": None if impute_value is None else str(impute_value),
        }
        out = pd.Series(groups)
        out = out.where(out.isna(), out.astype(str))
        return out, json.dumps(rule)

    # categorical/binary path
    s_str = s.astype(str)
    s_str[s.isna()] = np.nan

    if mapping is not None:
        groups = s_str.map(mapping)
    elif stype == "binary":
        uniq = [u for u in pd.Series(s_str.dropna().unique()).astype(str).tolist()]
        uniq = sorted(uniq)
        if len(uniq) >= 2:
            auto_map = {uniq[0]: 0, uniq[1]: 1}
            groups = s_str.map(auto_map)
            mapping = auto_map
        else:
            groups = s_str
    else:
        groups = s_str

    impute_value = None
    if missing_policy == "impute_mode":
        impute_value = _safe_mode(groups.dropna())
        groups = groups.fillna(impute_value)
    elif missing_policy == "as_own_group":
        groups = groups.fillna("MISSING")

    rule = {
        "kind": "categorical",
        "column": column,
        "mapping": mapping,
        "missing_policy": missing_policy,
        "impute_value": None if impute_value is None else str(impute_value),
    }
    out = pd.Series(groups)
    out = out.where(out.isna(), out.astype(str))
    return out, json.dumps(rule)


def apply_sensitive_rule(s_raw: pd.Series, rule: str, spec: dict) -> pd.Series:
    payload = json.loads(rule)
    kind = payload.get("kind", "categorical")
    missing_policy = payload.get("missing_policy", "drop")

    s = s_raw.copy()

    if kind == "numeric_split":
        threshold = float(payload["threshold"])
        v = pd.to_numeric(s, errors="coerce")
        groups = (v >= threshold).astype(float)
        groups[v.isna()] = np.nan
    else:
        s_str = s.astype(str)
        s_str[s.isna()] = np.nan
        mapping = payload.get("mapping")
        if mapping is not None:
            mapping = {str(k): v for k, v in mapping.items()}
            groups = s_str.map(mapping)
        else:
            groups = s_str

    if missing_policy == "impute_mode":
        impute = payload.get("impute_value")
        if impute is not None:
            groups = groups.fillna(impute)
        else:
            groups = groups.fillna(_safe_mode(pd.Series(groups).dropna()))
    elif missing_policy == "as_own_group":
        groups = groups.fillna("MISSING")

    out = pd.Series(groups)
    out = out.where(out.isna(), out.astype(str))
    return out


def fairness_penalty(
    y_true_bin,
    y_pred_bin,
    sensitive_groups,
    metric: str = "equal_opportunity",
) -> dict:
    metric = metric.lower()

    y_true = np.asarray(y_true_bin).astype(int)
    y_pred = np.asarray(y_pred_bin).astype(int)
    s = pd.Series(sensitive_groups)

    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "s": s})
    df = df[df["s"].notna()].copy()

    if df.empty:
        return {
            "delta_fair": np.nan,
            "tpr_by_group": {},
            "posrate_by_group": {},
            "precision_by_group": {},
            "tpr_g_min": np.nan,
            "tpr_g_max": np.nan,
            "posrate_g_min": np.nan,
            "posrate_g_max": np.nan,
        }

    tpr_by_group: dict[str, float] = {}
    posrate_by_group: dict[str, float] = {}
    precision_by_group: dict[str, float] = {}

    for g, gd in df.groupby("s"):
        positives = gd[gd["y_true"] == 1]
        if len(positives) > 0:
            tpr = float((positives["y_pred"] == 1).mean())
        else:
            tpr = np.nan
        tpr_by_group[str(g)] = tpr

        posrate_by_group[str(g)] = float((gd["y_pred"] == 1).mean())

        predicted_pos = gd[gd["y_pred"] == 1]
        if len(predicted_pos) > 0:
            precision_by_group[str(g)] = float((predicted_pos["y_true"] == 1).mean())
        else:
            precision_by_group[str(g)] = np.nan

    valid_tprs = np.array([v for v in tpr_by_group.values() if pd.notna(v)], dtype=float)
    if metric == "equal_opportunity":
        if len(valid_tprs) < 2:
            delta = 0.0
        else:
            delta = float(np.max(valid_tprs) - np.min(valid_tprs))
    else:
        # default/fallback metric
        if len(valid_tprs) < 2:
            delta = 0.0
        else:
            delta = float(np.max(valid_tprs) - np.min(valid_tprs))

    valid_posrates = np.array([v for v in posrate_by_group.values() if pd.notna(v)], dtype=float)

    return {
        "delta_fair": delta,
        "tpr_by_group": tpr_by_group,
        "posrate_by_group": posrate_by_group,
        "precision_by_group": precision_by_group,
        "tpr_g_min": (float(np.min(valid_tprs)) if len(valid_tprs) else np.nan),
        "tpr_g_max": (float(np.max(valid_tprs)) if len(valid_tprs) else np.nan),
        "posrate_g_min": (float(np.min(valid_posrates)) if len(valid_posrates) else np.nan),
        "posrate_g_max": (float(np.max(valid_posrates)) if len(valid_posrates) else np.nan),
    }
