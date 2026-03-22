from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd


@dataclass
class DatasetBundle:
    name: str
    X: pd.DataFrame
    y: pd.Series


_DIABETES_RENAME_MAP = {
    "preg": "Pregnancies",
    "plas": "Glucose",
    "pres": "BloodPressure",
    "skin": "SkinThickness",
    "insu": "Insulin",
    "mass": "BMI",
    "pedi": "DiabetesPedigreeFunction",
    "age": "Age",
    "class": "target",
}


def _datasets_dir() -> Path:
    return Path(__file__).resolve().parent / "datasets"


def _clean_xy(X: pd.DataFrame, y: pd.Series | pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    y = y.rename("target")

    mask = y.notna()
    X = X.loc[mask].copy()
    y = y.loc[mask].copy()

    y = y.astype(str)
    vc = y.value_counts(dropna=True)
    if vc.shape[0] > 2:
        top2 = vc.index[:2]
        keep = y.isin(top2)
        X = X.loc[keep].copy()
        y = y.loc[keep].copy()

    return X.reset_index(drop=True), y.reset_index(drop=True)


def load_openml_diabetes() -> DatasetBundle:
    path = _datasets_dir() / "openml_diabetes.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset CSV: {path}")

    df = pd.read_csv(path)
    target_col = "target"
    if target_col not in df.columns:
        raise ValueError(f"Expected '{target_col}' column in {path}. Found: {list(df.columns)}")

    y = df[target_col].copy()
    X = df.drop(columns=[target_col]).copy()
    X, y = _clean_xy(X, y)
    return DatasetBundle(name="openml::diabetes", X=X, y=y)


def load_local_nhanes_derived_diabetes_subset_2000() -> DatasetBundle:
    path = _datasets_dir() / "nhanes_derived_diabetes_subset_2000.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset CSV: {path}")

    df = pd.read_csv(path)
    target_col = "target"
    if target_col not in df.columns:
        raise ValueError(f"Expected '{target_col}' column in {path}. Found: {list(df.columns)}")

    y = df[target_col].copy()
    X = df.drop(columns=[target_col]).copy()
    X, y = _clean_xy(X, y)
    return DatasetBundle(name="local::nhanes-derived-diabetes-subset-2000", X=X, y=y)


_DATASET_LOADERS: dict[str, Callable[[], DatasetBundle]] = {
    "openml::diabetes": load_openml_diabetes,
    "diabetes": load_openml_diabetes,
    "openml_diabetes": load_openml_diabetes,
    "local::nhanes-derived-diabetes-subset-2000": load_local_nhanes_derived_diabetes_subset_2000,
    "local::nhanes_derived_diabetes_subset_2000": load_local_nhanes_derived_diabetes_subset_2000,
    "nhanes": load_local_nhanes_derived_diabetes_subset_2000,
    "nhanes-derived": load_local_nhanes_derived_diabetes_subset_2000,
    "nhanes_derived": load_local_nhanes_derived_diabetes_subset_2000,
}


def load_datasets_by_ids(dataset_ids: list[str]) -> list[DatasetBundle]:
    bundles: list[DatasetBundle] = []
    for ds in dataset_ids:
        key = ds.strip().lower()
        loader = _DATASET_LOADERS.get(key)
        if loader is None:
            raise ValueError(
                f"Unknown dataset id: {ds}. Supported ids: {sorted(_DATASET_LOADERS.keys())}"
            )
        bundles.append(loader())
    return bundles
