from __future__ import annotations

# Allow `python -m maga_algorithm` even when executed from inside the
# maga_algorithm/ directory, where Python otherwise resolves this file as a
# top-level module instead of the package entrypoint.
if __name__ == "maga_algorithm" and (__package__ is None or __package__ == ""):
    from pathlib import Path as _Path

    __package__ = __name__
    __path__ = [str(_Path(__file__).resolve().parent)]

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, BorderlineSMOTE, KMeansSMOTE, RandomOverSampler, SMOTE, SVMSMOTE
from sklearn.base import clone
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

try:
    from .augment import GeneratorOutput, generate_minority_synthetic, target_minority_count
    from .data import DatasetBundle, load_datasets_by_ids
    from .fairness import (
        apply_sensitive_rule,
        build_sensitive_groups,
        extract_sensitive_attribute,
        fairness_penalty,
        load_sensitive_lookup,
        resolve_sensitive_spec,
    )
    from .metrics import tune_threshold
    from .models import get_candidate_models
    from .preprocess import build_preprocessor
    from .sparsity import compute_sparsity_indicators
    from .utils import make_logger, set_seed
except ImportError:
    from augment import GeneratorOutput, generate_minority_synthetic, target_minority_count
    from data import DatasetBundle, load_datasets_by_ids
    from fairness import (
        apply_sensitive_rule,
        build_sensitive_groups,
        extract_sensitive_attribute,
        fairness_penalty,
        load_sensitive_lookup,
        resolve_sensitive_spec,
    )
    from metrics import tune_threshold
    from models import get_candidate_models
    from preprocess import build_preprocessor
    from sparsity import compute_sparsity_indicators
    from utils import make_logger, set_seed


NHANES_SUBSET_KEEP_COLS = [
    "BMI",
    "Age",
    "GenHlth",
    "HighBP",
    "Income",
    "PhysHlth",
    "Education",
    "MentHlth",
    "HighChol",
    "Sex",
    "Smoker",
    "Fruits",
    "DiffWalk",
    "PhysActivity",
    "Veggies",
    "HeartDiseaseorAttack",
]

SUPPORTED_OVERSAMPLERS = [
    "SMOTE",
    "ADASYN",
    "BORDERLINE_SMOTE",
    "SVM_SMOTE",
    "KMEANS_SMOTE",
    "RANDOM_OVER_SAMPLER",
    "SMOTE_BORDERLINE2",
]

SUPPORTED_GEN_METHODS = ["GREAT", "CTGAN", "TVAE", "COPULA", "GAUSSIAN_COPULA"]


@dataclass
class FullConfig:
    seeds: list[int]
    target_ratios: list[float]
    ctgan_epochs_list: list[int]
    model_names: list[str] | None = None
    dataset_ids: list[str] | None = None
    gen_method: str = "GREAT"
    train_size: float = 0.60
    val_size: float = 0.20
    test_size: float = 0.20
    lambdas: tuple[float, float, float, float] = (0.4, 0.3, 0.3, 0.0)
    enable_fairness: bool = False
    fairness_metric: str = "equal_opportunity"
    sensitive_lookup_path: str = "resources/sensitive_lookup.yaml"
    use_gen: bool = True
    oversampler_modes: list[str] | None = None

    def __post_init__(self) -> None:
        if self.oversampler_modes is None:
            self.oversampler_modes = ["SMOTE"]


def _parse_list(value: str, cast):
    items = [x.strip() for x in value.split(",") if x.strip()]
    return [cast(x) for x in items]


def _to_dense(X):
    return X.toarray() if hasattr(X, "toarray") else X


def _minority_proba(model, X, minority_label: str) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        classes = list(model.classes_)
        pos_idx = classes.index(minority_label)
        return proba[:, pos_idx]

    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        scores = np.asarray(scores)
        return 1.0 / (1.0 + np.exp(-scores))

    pred = model.predict(X)
    return (pred == minority_label).astype(float)


def _safe_log_loss(y_true_bin: np.ndarray, y_prob: np.ndarray) -> float:
    eps = 1e-8
    p = np.clip(y_prob, eps, 1.0 - eps)
    return float(log_loss(y_true_bin, p, labels=[0, 1]))


def _split_dataset(bundle: DatasetBundle, seed: int, train_size: float, val_size: float, test_size: float):
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        bundle.X,
        bundle.y,
        test_size=(1.0 - train_size),
        random_state=seed,
        stratify=bundle.y,
    )
    rel_test = test_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp,
        y_tmp,
        test_size=rel_test,
        random_state=seed,
        stratify=y_tmp,
    )
    return (
        X_train.reset_index(drop=True),
        X_val.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_val.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def _resample_by_mode(
    mode: str,
    Xtr_real,
    y_train: pd.Series,
    minority_label: str,
    target_minority: int,
    seed: int,
):
    minority_count = int((y_train == minority_label).sum())
    smote_k = max(1, min(5, minority_count - 1))
    if smote_k < 1:
        raise ValueError(f"{mode} skipped (too few minority samples)")

    strategy = {minority_label: int(target_minority)}
    mode_u = str(mode).upper()

    if mode_u == "SMOTE":
        sampler = SMOTE(random_state=seed, k_neighbors=smote_k, sampling_strategy=strategy)
    elif mode_u == "ADASYN":
        sampler = ADASYN(random_state=seed, n_neighbors=smote_k, sampling_strategy=strategy)
    elif mode_u == "BORDERLINE_SMOTE":
        sampler = BorderlineSMOTE(random_state=seed, k_neighbors=smote_k, sampling_strategy=strategy)
    elif mode_u == "SVM_SMOTE":
        sampler = SVMSMOTE(random_state=seed, k_neighbors=smote_k, sampling_strategy=strategy)
    elif mode_u == "KMEANS_SMOTE":
        sampler = KMeansSMOTE(random_state=seed, k_neighbors=smote_k, sampling_strategy=strategy)
    elif mode_u == "RANDOM_OVER_SAMPLER":
        sampler = RandomOverSampler(random_state=seed, sampling_strategy=strategy)
    elif mode_u == "SMOTE_BORDERLINE2":
        sampler = BorderlineSMOTE(random_state=seed, k_neighbors=smote_k, kind="borderline-2", sampling_strategy=strategy)
    else:
        raise ValueError(f"Unsupported oversampling mode: {mode}")

    return sampler.fit_resample(Xtr_real, y_train)


def _prepare_mode_data(
    mode: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    minority_label: str,
    target_ratio_r: float,
    seed: int,
    gen_output: GeneratorOutput,
):
    oversample_modes = set(SUPPORTED_OVERSAMPLERS)
    if mode in oversample_modes:
        pre = build_preprocessor(X_train)
        Xtr_real = _to_dense(pre.fit_transform(X_train))
        Xv = _to_dense(pre.transform(X_val))
        Xt = _to_dense(pre.transform(X_test))

        minority_count = int((y_train == minority_label).sum())
        majority_count = int((y_train != minority_label).sum())
        target_minority = target_minority_count(majority_count=majority_count, target_ratio_r=target_ratio_r)

        if target_minority <= minority_count:
            return Xtr_real, Xv, Xt, y_train.copy(), pre, len(Xtr_real), None

        Xtr, y_train_mode = _resample_by_mode(
            mode=mode,
            Xtr_real=Xtr_real,
            y_train=y_train,
            minority_label=minority_label,
            target_minority=target_minority,
            seed=seed,
        )
        return Xtr, Xv, Xt, y_train_mode, pre, len(Xtr), None

    synth = gen_output.filtered
    if len(synth) == 0:
        raise ValueError("GEN mode has zero valid synthetic samples")

    X_train_mode = pd.concat([X_train, synth], axis=0).reset_index(drop=True)
    y_train_mode = pd.concat(
        [y_train.reset_index(drop=True), pd.Series([minority_label] * len(synth), name=y_train.name)],
        axis=0,
    ).reset_index(drop=True)

    pre = build_preprocessor(X_train_mode)
    Xtr = _to_dense(pre.fit_transform(X_train_mode))
    Xv = _to_dense(pre.transform(X_val))
    Xt = _to_dense(pre.transform(X_test))

    return Xtr, Xv, Xt, y_train_mode, pre, len(X_train_mode), len(synth)


def _minority_stats(y: pd.Series, minority_label: str) -> tuple[int, int, float, float]:
    minority_count = int((y == minority_label).sum())
    majority_count = int((y != minority_label).sum())
    prop = minority_count / max(len(y), 1)
    ratio = minority_count / max(majority_count, 1)
    return minority_count, majority_count, prop, ratio


def _markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(no rows)"
    cols = df.columns.tolist()
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.to_numpy()]
    return "\n".join([header, sep] + rows)


def build_report(candidates_df: pd.DataFrame, selected_df: pd.DataFrame, cfg: FullConfig, best_gen_df: pd.DataFrame | None = None) -> str:
    lines: list[str] = []
    lines.append("# MAGA Algorithm Report")
    lines.append("")
    lines.append("## Grid")
    lines.append(f"- datasets: {cfg.dataset_ids}")
    lines.append(f"- seeds: {cfg.seeds}")
    lines.append(f"- target_ratio_r: {cfg.target_ratios}")
    lines.append(f"- generator epochs: {cfg.ctgan_epochs_list}")
    lines.append(f"- model filter: {cfg.model_names if cfg.model_names else 'all default models'}")
    lines.append(f"- oversamplers: {cfg.oversampler_modes}")
    lines.append(f"- generator: {cfg.gen_method}")
    lines.append(f"- fairness enabled: {cfg.enable_fairness}")
    lines.append(f"- fairness metric: {cfg.fairness_metric}")
    lines.append(f"- lambdas: {cfg.lambdas}")
    lines.append("")

    lines.append("## Selected summary by dataset / augmentation / model")
    summary_df = build_summary(selected_df)
    if summary_df.empty:
        lines.append("(no rows)")
    else:
        lines.append(_markdown_table(summary_df.round(4).head(30)))
    lines.append("")

    if best_gen_df is not None and not best_gen_df.empty:
        lines.append("## Best GEN rows by validation J")
        keep_cols = [
            c
            for c in [
                "dataset",
                "seed",
                "target_ratio_r",
                "ctgan_epochs",
                "augmentation_mode",
                "model",
                "VAL_J",
                "VAL_PR_AUC",
                "TEST_PR_AUC",
            ]
            if c in best_gen_df.columns
        ]
        lines.append(_markdown_table(best_gen_df[keep_cols].round(4)))
        lines.append("")

    lines.append("Selection protocol:")
    lines.append("- Baselines are reported per classifier.")
    lines.append("- GEN all classifiers are reported, plus an extra GEN best-by-VAL_J row.")
    lines.append("- VAL_J = λ1*PR_AUC + λ2*F1 + λ3*Recall - λ4*Δ_fair")
    return "\n".join(lines) + "\n"


def build_summary(selected_df: pd.DataFrame) -> pd.DataFrame:
    if selected_df.empty:
        return pd.DataFrame()

    group_cols = ["dataset", "augmentation_mode", "model"]
    if "selection_level" in selected_df.columns:
        group_cols.append("selection_level")

    summary = (
        selected_df.groupby(group_cols, as_index=False)
        .agg(
            n=("TEST_PR_AUC", "count"),
            PR_AUC_mean=("TEST_PR_AUC", "mean"),
            PR_AUC_std=("TEST_PR_AUC", "std"),
            F1_mean=("TEST_F1", "mean"),
            F1_std=("TEST_F1", "std"),
            Recall_mean=("TEST_Recall", "mean"),
            Recall_std=("TEST_Recall", "std"),
            BalAcc_mean=("TEST_BalAcc", "mean"),
            BalAcc_std=("TEST_BalAcc", "std"),
            MCC_mean=("TEST_MCC", "mean"),
            MCC_std=("TEST_MCC", "std"),
        )
        .sort_values(["dataset", "PR_AUC_mean", "F1_mean"], ascending=[True, False, False])
    )
    return summary


def build_summary_by_seed_method(selected_df: pd.DataFrame) -> pd.DataFrame:
    if selected_df.empty:
        return pd.DataFrame()

    df = selected_df.copy()
    df["method"] = df["augmentation_mode"].astype(str).apply(lambda m: "GEN" if m.startswith("GEN") else m)

    if "selection_level" in df.columns:
        def _method_view(row):
            if row["selection_level"] == "gen_best_by_J":
                return "GEN_BEST"
            return row["method"]
        df["method_view"] = df.apply(_method_view, axis=1)
    else:
        df["method_view"] = df["method"]

    summary = (
        df.groupby(["dataset", "seed", "method_view"], as_index=False)
        .agg(
            n_rows=("TEST_PR_AUC", "count"),
            TEST_PR_AUC_mean=("TEST_PR_AUC", "mean"),
            TEST_PR_AUC_std=("TEST_PR_AUC", "std"),
            TEST_F1_mean=("TEST_F1", "mean"),
            TEST_F1_std=("TEST_F1", "std"),
            TEST_Recall_mean=("TEST_Recall", "mean"),
            TEST_Recall_std=("TEST_Recall", "std"),
            TEST_BalAcc_mean=("TEST_BalAcc", "mean"),
            TEST_BalAcc_std=("TEST_BalAcc", "std"),
            TEST_MCC_mean=("TEST_MCC", "mean"),
            TEST_MCC_std=("TEST_MCC", "std"),
            VAL_PR_AUC_mean=("VAL_PR_AUC", "mean"),
            VAL_J_mean=("VAL_J", "mean"),
        )
        .sort_values(["dataset", "seed", "method_view"], ascending=[True, True, True])
    )
    return summary


def _save_outputs(
    candidates_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    mode_best_df: pd.DataFrame,
    cfg: FullConfig,
    out_dir: Path,
    log,
) -> None:
    candidates_path = out_dir / "results_candidates_full.csv"
    selected_path = out_dir / "results_selected_full.csv"
    mode_best_path = out_dir / "results_best_gen_full.csv"
    summary_path = out_dir / "summary_by_dataset.csv"
    summary_seed_method_path = out_dir / "summary_by_seed_method.csv"
    report_path = out_dir / "report.md"

    candidates_df.to_csv(candidates_path, index=False)
    selected_df.to_csv(selected_path, index=False)
    mode_best_df.to_csv(mode_best_path, index=False)

    summary_df = build_summary(selected_df)
    summary_df.to_csv(summary_path, index=False)

    summary_seed_method_df = build_summary_by_seed_method(selected_df)
    summary_seed_method_df.to_csv(summary_seed_method_path, index=False)

    report = build_report(candidates_df, selected_df, cfg, best_gen_df=mode_best_df)
    report_path.write_text(report, encoding="utf-8")

    log("\n=== MAGA Algorithm Experiment Completed ===")
    log(f"Candidates rows: {len(candidates_df)}")
    log(f"Best-GEN rows: {len(mode_best_df)}")
    log(f"Selected rows: {len(selected_df)}")
    log(f"Saved: {candidates_path}")
    log(f"Saved: {selected_path}")
    log(f"Saved: {mode_best_path}")
    log(f"Saved: {summary_path}")
    log(f"Saved: {summary_seed_method_path}")
    log(f"Saved: {report_path}")


def run_full_experiment(cfg: FullConfig, log):
    if not cfg.dataset_ids:
        raise ValueError("This standalone package requires explicit --datasets")

    bundles = load_datasets_by_ids([d.strip() for d in cfg.dataset_ids])

    filtered_bundles: list[DatasetBundle] = []
    for b in bundles:
        if b.name == "local::nhanes-derived-diabetes-subset-2000":
            missing_cols = [c for c in NHANES_SUBSET_KEEP_COLS if c not in b.X.columns]
            keep_cols = [c for c in NHANES_SUBSET_KEEP_COLS if c in b.X.columns]
            if missing_cols:
                log(f"[WARN] {b.name}: requested keep columns not found: {missing_cols}")
            if not keep_cols:
                raise ValueError(f"{b.name}: none of the requested keep columns exist")
            b = DatasetBundle(name=b.name, X=b.X[keep_cols].copy(), y=b.y.copy())
            log(f"[DATASET_FILTER] {b.name}: keeping {len(keep_cols)} features -> {keep_cols}")
        filtered_bundles.append(b)

    bundles = filtered_bundles
    log(f"Datasets in run: {[b.name for b in bundles]}")

    all_candidate_rows: list[dict] = []
    all_selected_rows: list[dict] = []
    all_mode_best_rows: list[dict] = []

    root = Path(__file__).resolve().parent
    lookup_path = Path(cfg.sensitive_lookup_path)
    if not lookup_path.is_absolute():
        lookup_path = root / lookup_path
    sensitive_lookup = load_sensitive_lookup(lookup_path)
    log(f"Sensitive lookup path: {lookup_path}")

    for bundle in bundles:
        for seed in cfg.seeds:
            for ratio in cfg.target_ratios:
                for epochs in cfg.ctgan_epochs_list:
                    set_seed(seed)
                    log(f"\n[GRID] dataset={bundle.name} seed={seed} ratio={ratio:.6f} epochs={epochs}")

                    X_train, X_val, X_test, y_train, y_val, y_test = _split_dataset(
                        bundle,
                        seed=seed,
                        train_size=cfg.train_size,
                        val_size=cfg.val_size,
                        test_size=cfg.test_size,
                    )

                    vc = y_train.value_counts()
                    if len(vc) != 2:
                        log(f"[WARN] skipping non-binary setup for {bundle.name} seed={seed}")
                        continue

                    minority_label = vc.idxmin()
                    minority_before, majority_before, prop_before, ratio_before = _minority_stats(y_train, minority_label)
                    sparsity = compute_sparsity_indicators(X_train=X_train, y_train=y_train, minority_label=minority_label)

                    sensitive_spec = resolve_sensitive_spec(bundle.name, sensitive_lookup)
                    sensitive_available = False
                    sensitive_rule = None
                    sensitive_column = None
                    sensitive_type = None
                    sensitive_notes = None
                    s_val_groups = None
                    s_test_groups = None

                    if sensitive_spec is None:
                        log(f"[FAIR] No sensitive lookup entry for dataset='{bundle.name}'.")
                    else:
                        try:
                            sensitive_column = sensitive_spec.get("column")
                            sensitive_type = sensitive_spec.get("type")
                            sensitive_notes = sensitive_spec.get("notes")

                            s_train_raw = extract_sensitive_attribute(X_train, sensitive_spec)
                            _s_train_groups, sensitive_rule = build_sensitive_groups(s_train_raw, sensitive_spec)

                            s_val_raw = extract_sensitive_attribute(X_val, sensitive_spec)
                            s_test_raw = extract_sensitive_attribute(X_test, sensitive_spec)
                            s_val_groups = apply_sensitive_rule(s_val_raw, sensitive_rule, sensitive_spec)
                            s_test_groups = apply_sensitive_rule(s_test_raw, sensitive_rule, sensitive_spec)
                            sensitive_available = True

                            log(
                                f"[FAIR] dataset={bundle.name}, column={sensitive_column}, type={sensitive_type}, "
                                f"metric={cfg.fairness_metric}, rule={sensitive_rule}"
                            )
                        except Exception as e:
                            log(f"[FAIR][WARN] Failed to prepare sensitive groups for {bundle.name}: {e}")

                    if cfg.enable_fairness and cfg.lambdas[3] > 0.0 and not sensitive_available:
                        log(
                            f"[FAIR][WARN] Fairness enabled but unavailable for dataset={bundle.name}; "
                            f"using Δ_fair=0.0 in objective."
                        )

                    gen_output = generate_minority_synthetic(
                        X_train=X_train,
                        y_train=y_train,
                        minority_label=minority_label,
                        target_ratio_r=ratio,
                        method_preference=cfg.gen_method,
                        random_state=seed,
                        ctgan_epochs=epochs,
                        log=log,
                    ) if cfg.use_gen else GeneratorOutput(
                        method_requested=str(cfg.gen_method),
                        method_used="DISABLED",
                        generated=X_train.iloc[0:0].copy(),
                        filtered=X_train.iloc[0:0].copy(),
                        fidelity_stats={},
                        discriminator_auc=None,
                    )

                    models = get_candidate_models(random_state=seed)
                    if cfg.model_names:
                        allowed = {m.strip() for m in cfg.model_names}
                        models = {k: v for k, v in models.items() if k in allowed}
                        if not models:
                            log(f"[WARN] no models left after filter {cfg.model_names}; skipping grid point")
                            continue

                    grid_candidate_rows: list[dict] = []
                    baseline_modes = [m.strip().upper() for m in (cfg.oversampler_modes or ["SMOTE"]) if m.strip()]
                    mode_list = list(baseline_modes)
                    if cfg.use_gen:
                        mode_list.append(f"GEN:{gen_output.method_used}")

                    for mode in mode_list:
                        try:
                            Xtr, Xv, Xt, y_train_mode, _pre, train_size_mode, synth_kept = _prepare_mode_data(
                                mode=mode,
                                X_train=X_train,
                                y_train=y_train,
                                X_val=X_val,
                                X_test=X_test,
                                minority_label=minority_label,
                                target_ratio_r=ratio,
                                seed=seed,
                                gen_output=gen_output,
                            )
                        except Exception as e:
                            log(f"[WARN] {bundle.name} seed={seed} ratio={ratio:.6f} ep={epochs} mode={mode} skipped: {e}")
                            continue

                        minority_after, majority_after, prop_after, ratio_after = _minority_stats(
                            y_train_mode if isinstance(y_train_mode, pd.Series) else pd.Series(y_train_mode),
                            minority_label,
                        )

                        for model_name, model in models.items():
                            log(
                                f"[TRAIN] dataset={bundle.name} seed={seed} ratio={ratio:.6f} ep={epochs} "
                                f"mode={mode} model={model_name}"
                            )
                            clf = clone(model)
                            try:
                                clf.fit(Xtr, y_train_mode)
                                val_prob = _minority_proba(clf, Xv, minority_label=minority_label)
                                y_val_bin = (y_val.to_numpy() == minority_label).astype(int)

                                fairness_fn = None
                                fairness_enabled_here = False
                                if cfg.enable_fairness and cfg.lambdas[3] > 0.0 and sensitive_available and s_val_groups is not None:
                                    fairness_enabled_here = True

                                    def _fairness_fn(y_pred_bin, _y_true=y_val_bin, _s=s_val_groups):
                                        return fairness_penalty(
                                            y_true_bin=_y_true,
                                            y_pred_bin=y_pred_bin,
                                            sensitive_groups=_s,
                                            metric=cfg.fairness_metric,
                                        )
                                    fairness_fn = _fairness_fn

                                tuned = tune_threshold(
                                    y_true_bin=y_val_bin,
                                    y_prob_pos=val_prob,
                                    lambdas=cfg.lambdas,
                                    fair_penalty=0.0,
                                    fairness_fn=fairness_fn,
                                    enable_fairness=fairness_enabled_here,
                                    target_recall=None,
                                    thresholds=np.arange(0.01, 1.0, 0.01),
                                )

                                y_test_bin = (y_test.to_numpy() == minority_label).astype(int)
                                test_prob = _minority_proba(clf, Xt, minority_label=minority_label)

                                fairness_fn_test = None
                                fairness_enabled_test = False
                                if cfg.enable_fairness and cfg.lambdas[3] > 0.0 and sensitive_available and s_test_groups is not None:
                                    fairness_enabled_test = True

                                    def _fairness_fn_test(y_pred_bin, _y_true=y_test_bin, _s=s_test_groups):
                                        return fairness_penalty(
                                            y_true_bin=_y_true,
                                            y_pred_bin=y_pred_bin,
                                            sensitive_groups=_s,
                                            metric=cfg.fairness_metric,
                                        )
                                    fairness_fn_test = _fairness_fn_test

                                tuned_test = tune_threshold(
                                    y_true_bin=y_test_bin,
                                    y_prob_pos=test_prob,
                                    lambdas=cfg.lambdas,
                                    fair_penalty=0.0,
                                    fairness_fn=fairness_fn_test,
                                    enable_fairness=fairness_enabled_test,
                                    target_recall=None,
                                    thresholds=[tuned.threshold],
                                )

                                is_gen_mode = str(mode).startswith("GEN")
                                row = {
                                    "dataset": bundle.name,
                                    "seed": seed,
                                    "target_ratio_r": float(ratio),
                                    "target_ratio_r_actual": float(ratio),
                                    "ctgan_epochs": epochs,
                                    "augmentation_mode": mode,
                                    "model": model_name,
                                    "minority_label": str(minority_label),
                                    "VAL_PR_AUC": tuned.pr_auc,
                                    "VAL_F1": tuned.f1,
                                    "VAL_Recall": tuned.recall,
                                    "VAL_BalAcc": tuned.bal_acc,
                                    "VAL_MCC": tuned.mcc,
                                    "VAL_logloss": _safe_log_loss(y_val_bin, val_prob),
                                    "threshold": tuned.threshold,
                                    "J": tuned.objective_j,
                                    "VAL_fair_penalty": tuned.fair_penalty,
                                    "VAL_tpr_g_min": tuned.tpr_g_min,
                                    "VAL_tpr_g_max": tuned.tpr_g_max,
                                    "VAL_posrate_g_min": tuned.posrate_g_min,
                                    "VAL_posrate_g_max": tuned.posrate_g_max,
                                    "TEST_PR_AUC": tuned_test.pr_auc,
                                    "TEST_F1": tuned_test.f1,
                                    "TEST_Recall": tuned_test.recall,
                                    "TEST_BalAcc": tuned_test.bal_acc,
                                    "TEST_MCC": tuned_test.mcc,
                                    "TEST_fair_penalty": tuned_test.fair_penalty,
                                    "TEST_tpr_g_min": tuned_test.tpr_g_min,
                                    "TEST_tpr_g_max": tuned_test.tpr_g_max,
                                    "TEST_posrate_g_min": tuned_test.posrate_g_min,
                                    "TEST_posrate_g_max": tuned_test.posrate_g_max,
                                    "TEST_logloss": _safe_log_loss(y_test_bin, test_prob),
                                    "fairness_enabled": bool(cfg.enable_fairness and cfg.lambdas[3] > 0.0),
                                    "fairness_available": bool(sensitive_available),
                                    "fairness_metric": cfg.fairness_metric,
                                    "sensitive_dataset_id": bundle.name,
                                    "sensitive_column": sensitive_column,
                                    "sensitive_type": sensitive_type,
                                    "sensitive_rule": sensitive_rule,
                                    "sensitive_notes": sensitive_notes,
                                    "gen_method_requested": cfg.gen_method,
                                    "gen_method_used": gen_output.method_used if is_gen_mode else "none",
                                    "gen_generated_n": len(gen_output.generated) if is_gen_mode else 0,
                                    "gen_kept_n": len(gen_output.filtered) if is_gen_mode else 0,
                                    "gen_discriminator_auc": gen_output.discriminator_auc if is_gen_mode else np.nan,
                                    "gen_fid_initial": gen_output.fidelity_stats.get("initial", np.nan) if is_gen_mode else np.nan,
                                    "gen_fid_after_nan_inf": gen_output.fidelity_stats.get("after_nan_inf", np.nan) if is_gen_mode else np.nan,
                                    "gen_fid_after_category": gen_output.fidelity_stats.get("after_category", np.nan) if is_gen_mode else np.nan,
                                    "gen_fid_after_range": gen_output.fidelity_stats.get("after_range", np.nan) if is_gen_mode else np.nan,
                                    "gen_fid_after_duplicates": gen_output.fidelity_stats.get("after_duplicates", np.nan) if is_gen_mode else np.nan,
                                    "gen_is_conditional": bool(gen_output.gen_is_conditional) if is_gen_mode else False,
                                    "gen_label_col": gen_output.gen_label_col if is_gen_mode else None,
                                    "gen_conditional_sampling": gen_output.gen_conditional_sampling if is_gen_mode else "none",
                                    "train_minority_before": minority_before,
                                    "train_majority_before": majority_before,
                                    "train_minority_prop_before": prop_before,
                                    "train_ratio_before": ratio_before,
                                    "train_minority_after": minority_after,
                                    "train_majority_after": majority_after,
                                    "train_minority_prop_after": prop_after,
                                    "train_ratio_after": ratio_after,
                                    "train_size_mode": train_size_mode,
                                    "synth_rows_used": synth_kept if synth_kept is not None else 0,
                                    "sparse_minority_count": sparsity.get("sparse_minority_count", np.nan),
                                    "sparse_majority_count": sparsity.get("sparse_majority_count", np.nan),
                                    "sparse_minority_prop": sparsity.get("sparse_minority_prop", np.nan),
                                    "sparse_minority_feature_dim": sparsity.get("sparse_minority_feature_dim", np.nan),
                                    "sparse_minority_knn_mean": sparsity.get("sparse_minority_knn_mean", np.nan),
                                    "sparse_minority_knn_median": sparsity.get("sparse_minority_knn_median", np.nan),
                                    "sparse_minority_knn_p90": sparsity.get("sparse_minority_knn_p90", np.nan),
                                    "train_sep_auc": sparsity.get("train_sep_auc", np.nan),
                                }

                                all_candidate_rows.append(row)
                                grid_candidate_rows.append(row)
                            except Exception as e:
                                log(
                                    f"[WARN] training failed dataset={bundle.name} seed={seed} ratio={ratio:.6f} "
                                    f"ep={epochs} mode={mode} model={model_name}: {e}"
                                )

                    if not grid_candidate_rows:
                        log(f"[WARN] no successful candidates for dataset={bundle.name}, seed={seed}, ratio={ratio}, epochs={epochs}")
                        continue

                    def _cls_key(d: dict):
                        fair = d.get("VAL_fair_penalty", np.nan)
                        fair_key = -float(fair) if pd.notna(fair) else -np.inf
                        return (
                            float(d.get("J", -np.inf)),
                            float(d.get("VAL_PR_AUC", -np.inf)),
                            float(d.get("VAL_F1", -np.inf)),
                            float(d.get("VAL_Recall", -np.inf)),
                            fair_key,
                        )

                    baseline_set = set(baseline_modes)
                    baseline_rows = [r for r in grid_candidate_rows if r.get("augmentation_mode") in baseline_set]
                    gen_rows = [r for r in grid_candidate_rows if str(r.get("augmentation_mode", "")).startswith("GEN")]

                    gen_best_row = None
                    if gen_rows:
                        gen_best_row = max(gen_rows, key=_cls_key)
                        gen_best = {**gen_best_row, "selection_level": "gen_best_by_J", "VAL_J": gen_best_row.get("J", np.nan)}
                        all_mode_best_rows.append(gen_best)

                    def _as_compare_row(r: dict, level: str) -> dict:
                        out = {**r, "selection_level": level}
                        out["VAL_J"] = out.get("J", np.nan)
                        return out

                    gen_all_rows = [_as_compare_row(r, "gen_all_models") for r in gen_rows]
                    comparison_rows = [_as_compare_row(r, "baseline_all_models") for r in baseline_rows]
                    comparison_rows.extend(gen_all_rows)
                    if gen_best_row is not None:
                        comparison_rows.append(_as_compare_row(gen_best_row, "gen_best_by_J"))

                    all_selected_rows.extend(comparison_rows)
                    log(
                        f"[SELECT] dataset={bundle.name} seed={seed} ratio={ratio:.6f} ep={epochs} => "
                        f"baselines={len(baseline_rows)} rows + gen_all={len(gen_all_rows)} rows + "
                        f"gen_best={1 if gen_best_row is not None else 0} row"
                    )

    candidates_df = pd.DataFrame(all_candidate_rows)
    selected_df = pd.DataFrame(all_selected_rows)
    mode_best_df = pd.DataFrame(all_mode_best_rows)
    if mode_best_df.empty:
        mode_best_df = pd.DataFrame(
            columns=[
                "dataset",
                "seed",
                "target_ratio_r",
                "ctgan_epochs",
                "augmentation_mode",
                "model",
                "VAL_J",
                "VAL_PR_AUC",
                "TEST_PR_AUC",
                "selection_level",
            ]
        )
    return candidates_df, selected_df, mode_best_df


def cleanup_generated_files(root: Path) -> tuple[int, int]:
    removed_files = 0
    removed_dirs = 0

    results_root = root / "results"
    if results_root.exists():
        for path in sorted(results_root.rglob("*")):
            if path.is_file() and path.name != ".gitkeep":
                path.unlink(missing_ok=True)
                removed_files += 1

    for cache_name in ["__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".ipynb_checkpoints"]:
        for path in sorted(root.rglob(cache_name)):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
                removed_dirs += 1

    for path in sorted(root.rglob("*.pyc")):
        if path.is_file():
            path.unlink(missing_ok=True)
            removed_files += 1

    return removed_files, removed_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the standalone MAGA experiment")
    parser.add_argument(
        "--oversamplers",
        type=str,
        default="SMOTE,ADASYN,BORDERLINE_SMOTE,SVM_SMOTE,KMEANS_SMOTE,RANDOM_OVER_SAMPLER,SMOTE_BORDERLINE2",
        help="Comma-separated oversamplers: SMOTE,ADASYN,BORDERLINE_SMOTE,SVM_SMOTE,KMEANS_SMOTE,RANDOM_OVER_SAMPLER,SMOTE_BORDERLINE2",
    )
    parser.add_argument(
        "--gen-method",
        type=str,
        default="GREAT",
        help="Generator method: GREAT | CTGAN | TVAE | COPULA | GAUSSIAN_COPULA",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="openml::diabetes,local::nhanes-derived-diabetes-subset-2000",
        help="Comma-separated dataset ids: openml::diabetes,local::nhanes-derived-diabetes-subset-2000",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42",
        help="Comma-separated seeds, e.g. 42",
    )
    parser.add_argument(
        "--ratios",
        type=str,
        default="0.5",
        help="Comma-separated target ratios, e.g. 0.5",
    )
    parser.add_argument(
        "--epochs",
        type=str,
        default="300",
        help="Comma-separated generator epochs, e.g. 300",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="RandomForest,LogReg,HistGB,DecisionTree,GaussianNB,SVC_rbf_cal",
        help="Comma-separated model names, e.g. RandomForest,LogReg,HistGB,DecisionTree,GaussianNB,SVC_rbf_cal",
    )
    parser.add_argument(
        "--enable-fairness",
        action="store_true",
        default=True,
        help="Enable fairness penalty term Δ_fair in the threshold objective.",
    )
    parser.add_argument(
        "--lambda4",
        type=float,
        default=0.2,
        help="Override lambda4 in J = λ1*PR_AUC + λ2*F1 + λ3*Recall - λ4*Δ_fair",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Remove generated results/log files and common cache directories under maga_algorithm/, then exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    root = Path(__file__).resolve().parent
    if args.cleanup:
        removed_files, removed_dirs = cleanup_generated_files(root)
        print(
            f"[CLEANUP] removed {removed_files} generated file(s) and {removed_dirs} cache directories under {root}"
        )
        return

    seeds = _parse_list(args.seeds, int)
    ratios = _parse_list(args.ratios, float)
    epochs = _parse_list(args.epochs, int)
    models = _parse_list(args.models, str)
    datasets = _parse_list(args.datasets, str)
    oversamplers = _parse_list(args.oversamplers, str)
    gen_method = str(args.gen_method).upper()

    invalid_overs = [m for m in oversamplers if m.upper() not in SUPPORTED_OVERSAMPLERS]
    if invalid_overs:
        raise ValueError(f"Unsupported oversamplers: {invalid_overs}. Supported: {SUPPORTED_OVERSAMPLERS}")

    if gen_method not in SUPPORTED_GEN_METHODS:
        raise ValueError(f"Unsupported --gen-method={gen_method}. Supported: {SUPPORTED_GEN_METHODS}")

    lambdas = (0.4, 0.3, 0.3, 0.0)
    if args.lambda4 is not None:
        lambdas = (lambdas[0], lambdas[1], lambdas[2], float(args.lambda4))

    cfg = FullConfig(
        seeds=seeds,
        target_ratios=ratios,
        ctgan_epochs_list=epochs,
        model_names=models,
        dataset_ids=datasets,
        gen_method=gen_method,
        lambdas=lambdas,
        enable_fairness=bool(args.enable_fairness),
        fairness_metric="equal_opportunity",
        sensitive_lookup_path="resources/sensitive_lookup.yaml",
        use_gen=True,
        oversampler_modes=[m.upper() for m in oversamplers],
    )

    out_dir = root / "results" / "full"
    out_dir.mkdir(parents=True, exist_ok=True)

    log_file = out_dir / "logs_full.txt"
    if log_file.exists():
        log_file.unlink()
    log = make_logger(log_file)

    log("Standalone MAGA experiment starting...")
    log(f"Config: {cfg}")

    candidates_df, selected_df, mode_best_df = run_full_experiment(cfg=cfg, log=log)
    _save_outputs(candidates_df, selected_df, mode_best_df, cfg, out_dir, log)


if __name__ == "__main__":
    main()
