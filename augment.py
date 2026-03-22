from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import inspect

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

try:
    from .preprocess import build_preprocessor, detect_feature_types
except ImportError:
    from preprocess import build_preprocessor, detect_feature_types


@dataclass
class GeneratorOutput:
    method_requested: str
    method_used: str
    generated: pd.DataFrame
    filtered: pd.DataFrame
    fidelity_stats: dict
    discriminator_auc: float | None
    gen_is_conditional: bool = False
    gen_label_col: str | None = None
    gen_conditional_sampling: str = "none"


def build_generator_train_df(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    label_col: str = "__label__",
) -> pd.DataFrame:
    if label_col in X_train.columns:
        raise ValueError(f"label_col '{label_col}' collides with a feature column")

    df = X_train.copy().reset_index(drop=True)
    cat_cols = df.select_dtypes(include=["category"]).columns.tolist()
    for c in cat_cols:
        df[c] = df[c].astype(str)

    y = y_train.reset_index(drop=True).astype(str)
    df[label_col] = y
    return df


def target_minority_count(majority_count: int, target_ratio_r: float) -> int:
    target_ratio_r = min(max(target_ratio_r, 0.01), 0.95)
    return int(np.ceil((target_ratio_r * majority_count) / (1.0 - target_ratio_r)))


def _bootstrap_noise(minority_df: pd.DataFrame, n_samples: int, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    sampled = minority_df.sample(n=n_samples, replace=True, random_state=random_state).reset_index(drop=True)
    num_cols, _ = detect_feature_types(minority_df)

    for col in num_cols:
        std = float(minority_df[col].std())
        scale = 0.01 * (std if np.isfinite(std) and std > 0 else 1.0)
        sampled[col] = pd.to_numeric(sampled[col], errors="coerce") + rng.normal(0, scale, size=n_samples)

    return sampled


def _conditional_sample_with_fallback(
    synthesizer,
    n_samples: int,
    label_col: str,
    minority_label: str,
) -> tuple[pd.DataFrame, str, bool]:
    minority_label = str(minority_label)

    if hasattr(synthesizer, "sample_from_conditions"):
        try:
            from sdv.sampling import Condition

            cond = Condition(num_rows=n_samples, column_values={label_col: minority_label})
            sampled = synthesizer.sample_from_conditions([cond])
            sampled = sampled[sampled[label_col].astype(str) == minority_label]
            if len(sampled) >= n_samples:
                return sampled.iloc[:n_samples].reset_index(drop=True), "sample_from_conditions", True
        except Exception:
            pass

    chunks = []
    needed = n_samples
    attempts = 0
    max_attempts = 8

    while needed > 0 and attempts < max_attempts:
        attempts += 1
        draw_n = max(needed * 6, n_samples)
        sampled = synthesizer.sample(num_rows=draw_n)
        keep = sampled[sampled[label_col].astype(str) == minority_label]
        if not keep.empty:
            chunks.append(keep.iloc[:needed].copy())
            needed -= len(chunks[-1])

    if chunks:
        out = pd.concat(chunks, ignore_index=True)
    else:
        out = pd.DataFrame(columns=getattr(sampled, "columns", []))

    return out.iloc[:n_samples].reset_index(drop=True), "filter_fallback", False


def _init_be_great_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    epochs: int,
    minority_label: str,
    label_col: str,
):
    try:
        from be_great import GReaT
    except Exception as e:
        raise ImportError("be_great is not installed. Install with: pip install be-great") from e

    train_df = build_generator_train_df(X_train=X_train, y_train=y_train, label_col=label_col)
    minority_label = str(minority_label)
    train_minority = train_df[train_df[label_col].astype(str) == minority_label].copy()
    if train_minority.empty:
        raise ValueError("No minority rows available for GReaT training")

    great_kwargs: dict = {
        "llm": "distilgpt2",
        "save_strategy": "no",
    }
    fit_epochs = int(max(1, epochs))
    try:
        sig = inspect.signature(GReaT)
        if "llm" not in sig.parameters:
            great_kwargs.pop("llm", None)
        if "epochs" in sig.parameters:
            great_kwargs["epochs"] = fit_epochs
        elif "num_train_epochs" in sig.parameters:
            great_kwargs["num_train_epochs"] = fit_epochs
    except Exception:
        pass

    model = GReaT(**great_kwargs)

    fit_kwargs: dict = {}
    try:
        fit_sig = inspect.signature(model.fit)
        if "batch_size" in fit_sig.parameters:
            fit_kwargs["batch_size"] = min(64, max(8, len(train_minority) // 20 or 16))
    except Exception:
        pass

    model.fit(train_minority, **fit_kwargs)
    return model, fit_epochs


def _sample_be_great_model(model, n_samples: int, label_col: str, minority_label: str) -> pd.DataFrame:
    sampled = None
    try:
        sample_sig = inspect.signature(model.sample)
        if "n_samples" in sample_sig.parameters:
            sampled = model.sample(n_samples=n_samples)
        elif "num_samples" in sample_sig.parameters:
            sampled = model.sample(num_samples=n_samples)
    except Exception:
        sampled = None

    if sampled is None:
        sampled = model.sample(n_samples)

    if not isinstance(sampled, pd.DataFrame):
        sampled = pd.DataFrame(sampled)

    sampled = sampled.copy()
    if label_col in sampled.columns:
        sampled = sampled[sampled[label_col].astype(str) == str(minority_label)].copy()
        sampled = sampled.drop(columns=[label_col], errors="ignore")

    return sampled.reset_index(drop=True)


def _train_be_great_generator(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_samples: int,
    epochs: int,
    minority_label: str,
    label_col: str,
) -> tuple[pd.DataFrame, str, bool, str]:
    model, fit_epochs = _init_be_great_model(
        X_train=X_train,
        y_train=y_train,
        epochs=epochs,
        minority_label=minority_label,
        label_col=label_col,
    )
    sampled = _sample_be_great_model(
        model=model,
        n_samples=n_samples,
        label_col=label_col,
        minority_label=minority_label,
    )
    return sampled, f"GREAT_minority_only_ep{fit_epochs}", False, "minority_only"


def _train_sdv_generator(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_samples: int,
    method: str,
    random_state: int,
    epochs: int,
    minority_label: str,
    label_col: str,
) -> tuple[pd.DataFrame, str, bool, str]:
    from sdv.metadata import SingleTableMetadata
    from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer, TVAESynthesizer

    train_df = build_generator_train_df(X_train=X_train, y_train=y_train, label_col=label_col)

    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(data=train_df)
    try:
        metadata.update_column(label_col, sdtype="categorical")
    except Exception:
        pass

    method = method.upper()
    if method == "CTGAN":
        synthesizer = CTGANSynthesizer(metadata, epochs=epochs, verbose=False)
    elif method == "TVAE":
        synthesizer = TVAESynthesizer(metadata, epochs=epochs, verbose=False)
    elif method == "GAUSSIAN_COPULA":
        synthesizer = GaussianCopulaSynthesizer(metadata)
    else:
        raise ValueError(f"Unsupported SDV method: {method}")

    synthesizer.fit(train_df)

    sampled, sampling_mode, is_conditional = _conditional_sample_with_fallback(
        synthesizer=synthesizer,
        n_samples=n_samples,
        label_col=label_col,
        minority_label=str(minority_label),
    )

    if label_col in sampled.columns:
        sampled_features = sampled.drop(columns=[label_col]).copy()
    else:
        sampled_features = sampled.copy()

    method_used = f"{method}_{'conditional' if sampling_mode == 'sample_from_conditions' else 'filter_fallback'}"
    return sampled_features.reset_index(drop=True), method_used, is_conditional, sampling_mode


def _fidelity_filter(
    synth_df: pd.DataFrame,
    minority_train_df: pd.DataFrame,
    full_train_df: pd.DataFrame,
    iqr_k: float = 1.5,
) -> tuple[pd.DataFrame, dict]:
    feature_cols = full_train_df.columns.tolist()

    df = synth_df.copy()
    for c in feature_cols:
        if c not in df.columns:
            df[c] = np.nan
    df = df[feature_cols].copy()

    minority_train_df = minority_train_df[feature_cols].copy()
    full_train_df = full_train_df[feature_cols].copy()

    stats = {
        "initial": len(df),
        "after_nan_inf": 0,
        "after_category": 0,
        "after_range": 0,
        "after_duplicates": 0,
    }

    num_cols, cat_cols = detect_feature_types(minority_train_df)

    if num_cols:
        minority_num = minority_train_df[num_cols].copy()
        for nc in num_cols:
            minority_num[nc] = pd.to_numeric(minority_num[nc], errors="coerce")

        for c in num_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df.loc[~np.isfinite(df[c].to_numpy()), c] = np.nan

            real = pd.to_numeric(minority_train_df[c], errors="coerce").dropna()
            median_fallback = float(real.median()) if not real.empty else 0.0

            miss_idx = df.index[df[c].isna()].tolist()
            for ridx in miss_idx:
                row = df.loc[ridx, num_cols]
                known_feats = [f for f in num_cols if f != c and pd.notna(row[f])]
                if known_feats:
                    cand = minority_num[known_feats + [c]].dropna()
                    if not cand.empty:
                        vals = row[known_feats].to_numpy(dtype=float)
                        X = cand[known_feats].to_numpy(dtype=float)
                        d = ((X - vals) ** 2).sum(axis=1)
                        k = min(5, len(cand))
                        nn_idx = np.argpartition(d, k - 1)[:k]
                        nn_mean = float(cand.iloc[nn_idx][c].mean())
                        if np.isfinite(nn_mean):
                            df.at[ridx, c] = nn_mean
                            continue
                df.at[ridx, c] = median_fallback

    for c in cat_cols:
        real = minority_train_df[c].dropna().astype(str)
        if real.empty:
            continue
        mode_v = real.mode().iloc[0]
        df[c] = df[c].astype("string")
        df[c] = df[c].fillna(mode_v)

    if num_cols:
        finite_mask = np.isfinite(df[num_cols].to_numpy()).all(axis=1)
    else:
        finite_mask = np.ones(len(df), dtype=bool)
    df = df.loc[finite_mask].dropna().copy()
    stats["after_nan_inf"] = len(df)

    for c in cat_cols:
        allowed_vals = minority_train_df[c].dropna().astype(str).unique().tolist()
        if not allowed_vals:
            continue
        allowed = set(allowed_vals)
        mode_v = pd.Series(allowed_vals).mode().iloc[0]

        def _repair_cat(v: object) -> str:
            import difflib

            sv = str(v)
            if sv in allowed:
                return sv
            close = difflib.get_close_matches(sv, allowed_vals, n=1, cutoff=0.0)
            return close[0] if close else mode_v

        df[c] = df[c].astype(str).map(_repair_cat)
    stats["after_category"] = len(df)

    if num_cols and not df.empty:
        for c in num_cols:
            real = pd.to_numeric(minority_train_df[c], errors="coerce").dropna()
            if real.empty:
                continue
            p1 = float(np.percentile(real, 1))
            p99 = float(np.percentile(real, 99))
            iqr = float(np.percentile(real, 75) - np.percentile(real, 25))
            low = p1 - iqr_k * iqr
            high = p99 + iqr_k * iqr
            df[c] = pd.to_numeric(df[c], errors="coerce").clip(lower=low, upper=high)

        finite_mask = np.isfinite(df[num_cols].to_numpy()).all(axis=1)
        df = df.loc[finite_mask].copy()
    stats["after_range"] = len(df)

    if not df.empty:
        full_keys = set(map(tuple, full_train_df.astype(str).to_numpy()))
        synth_keys = df.astype(str).apply(tuple, axis=1)
        keep = ~synth_keys.isin(full_keys)
        df = df.loc[keep].drop_duplicates().copy()
    stats["after_duplicates"] = len(df)

    return df.reset_index(drop=True), stats


def _discriminator_auc(real_minority: pd.DataFrame, synth: pd.DataFrame, random_state: int = 42) -> float | None:
    if len(real_minority) < 10 or len(synth) < 10:
        return None

    n = min(len(real_minority), len(synth), 2000)
    real = real_minority.sample(n=n, random_state=random_state)
    fake = synth.sample(n=n, random_state=random_state)

    X = pd.concat([real, fake], axis=0).reset_index(drop=True)
    y = np.array([1] * n + [0] * n)

    pre = build_preprocessor(X)
    Xp = pre.fit_transform(X)

    Xtr, Xte, ytr, yte = train_test_split(Xp, y, test_size=0.3, random_state=random_state, stratify=y)
    clf = LogisticRegression(max_iter=1500)
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xte)[:, 1]
    return float(roc_auc_score(yte, proba))


def _normalize_method(method: str) -> str:
    method_u = str(method).upper()
    if method_u == "COPULA":
        return "GAUSSIAN_COPULA"
    return method_u


def _generate_once_by_method(
    method: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    minority_df: pd.DataFrame,
    n_samples: int,
    random_state: int,
    ctgan_epochs: int,
    minority_label: str,
    label_col: str,
) -> tuple[pd.DataFrame, str, bool, str]:
    method = _normalize_method(method)
    if n_samples <= 0:
        return X_train.iloc[0:0].copy(), "NONE", False, "none"

    if method == "BOOTSTRAP_NOISE":
        out = _bootstrap_noise(minority_df, n_samples=n_samples, random_state=random_state)
        return out, "BOOTSTRAP_NOISE", False, "none"
    if method == "GREAT":
        return _train_be_great_generator(
            X_train=X_train,
            y_train=y_train,
            n_samples=n_samples,
            epochs=ctgan_epochs,
            minority_label=str(minority_label),
            label_col=label_col,
        )
    return _train_sdv_generator(
        X_train=X_train,
        y_train=y_train,
        n_samples=n_samples,
        method=method,
        random_state=random_state,
        epochs=ctgan_epochs,
        minority_label=str(minority_label),
        label_col=label_col,
    )


def generate_minority_synthetic(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    minority_label: str,
    target_ratio_r: float,
    method_preference: str,
    random_state: int,
    ctgan_epochs: int,
    log: Callable[[str], None],
    fallback_order: list[str] | None = None,
) -> GeneratorOutput:
    label_col = "__label__"

    minority_df = X_train[y_train == minority_label].copy().reset_index(drop=True)
    majority_count = int((y_train != minority_label).sum())
    minority_count = int((y_train == minority_label).sum())

    desired_minority = target_minority_count(majority_count, target_ratio_r)
    n_samples = max(0, desired_minority - minority_count)

    requested = _normalize_method(method_preference)
    if n_samples <= 0:
        empty = X_train.iloc[0:0].copy()
        return GeneratorOutput(
            method_requested=requested,
            method_used="NONE",
            generated=empty,
            filtered=empty,
            fidelity_stats={"initial": 0, "after_nan_inf": 0, "after_category": 0, "after_range": 0, "after_duplicates": 0},
            discriminator_auc=None,
            gen_is_conditional=False,
            gen_label_col=label_col,
            gen_conditional_sampling="none",
        )

    if requested == "GREAT" and fallback_order is None:
        fallback_chain = [requested]
    elif fallback_order is None:
        fallback_chain = []
        if requested in {"CTGAN", "TVAE", "GAUSSIAN_COPULA", "GREAT", "BOOTSTRAP_NOISE"}:
            fallback_chain.append(requested)
        for m in ["CTGAN", "TVAE", "GAUSSIAN_COPULA", "GREAT", "BOOTSTRAP_NOISE"]:
            if m not in fallback_chain:
                fallback_chain.append(m)
    else:
        fallback_chain = [_normalize_method(m) for m in fallback_order]
        if requested not in fallback_chain:
            fallback_chain = [requested] + fallback_chain

    generated = None
    used = None
    errors: list[str] = []
    gen_is_conditional = False
    gen_conditional_sampling = "none"
    great_cache: dict[str, object] = {}

    def _run_fallback(n_target: int) -> tuple[pd.DataFrame, str, bool, str]:
        local_errors: list[str] = []
        for method in fallback_chain:
            try:
                if method == "GREAT":
                    if "model" not in great_cache:
                        model, fit_epochs = _init_be_great_model(
                            X_train=X_train,
                            y_train=y_train,
                            epochs=ctgan_epochs,
                            minority_label=str(minority_label),
                            label_col=label_col,
                        )
                        great_cache["model"] = model
                        great_cache["fit_epochs"] = fit_epochs
                        log(f"[GEN][GREAT] trained local model once (epochs={fit_epochs})")
                    sampled = _sample_be_great_model(
                        model=great_cache["model"],
                        n_samples=n_target,
                        label_col=label_col,
                        minority_label=str(minority_label),
                    )
                    fit_epochs = int(great_cache.get("fit_epochs", ctgan_epochs))
                    if local_errors:
                        errors.extend(local_errors)
                    return sampled, f"GREAT_minority_only_ep{fit_epochs}", False, "minority_only"

                generated_once = _generate_once_by_method(
                    method=method,
                    X_train=X_train,
                    y_train=y_train,
                    minority_df=minority_df,
                    n_samples=n_target,
                    random_state=random_state,
                    ctgan_epochs=ctgan_epochs,
                    minority_label=str(minority_label),
                    label_col=label_col,
                )
                if local_errors:
                    errors.extend(local_errors)
                return generated_once
            except Exception as e:
                local_errors.append(f"{method}: {e}")
        if local_errors:
            errors.extend(local_errors)
        if requested == "GREAT":
            raise RuntimeError("GREAT generation failed with strict mode (no fallback): " + " | ".join(local_errors))
        out = _bootstrap_noise(minority_df, n_samples=n_target, random_state=random_state)
        return out, "BOOTSTRAP_NOISE", False, "none"

    generated, used, gen_is_conditional, gen_conditional_sampling = _run_fallback(n_samples)
    filtered, fidelity_stats = _fidelity_filter(generated, minority_df, X_train)

    topup_used = None
    round_idx = 0
    no_progress_rounds = 0
    while len(filtered) < n_samples and round_idx < 20:
        round_idx += 1
        before = len(filtered)
        shortage = n_samples - before
        factor = 1.2 if round_idx <= 2 else 1.1
        topup_target = int(np.ceil(shortage * factor))

        topup_raw, topup_used_round, _, _ = _run_fallback(topup_target)
        topup_filtered, _ = _fidelity_filter(topup_raw, minority_df, X_train)

        filtered = (
            pd.concat([filtered, topup_filtered], axis=0, ignore_index=True)
            .drop_duplicates()
            .reset_index(drop=True)
        )
        topup_used = topup_used_round

        gained = len(filtered) - before
        log(
            f"[GEN][TOPUP_SINGLE#{round_idx}] shortage={shortage}, factor={factor:.2f}, "
            f"topup_target={topup_target}, generated={len(topup_raw)}, "
            f"kept={len(topup_filtered)}, gained={gained}, final={len(filtered)}"
        )

        if gained <= 0:
            no_progress_rounds += 1
        else:
            no_progress_rounds = 0

        if no_progress_rounds >= 3:
            extra_target = max(shortage * 3, 50)
            extra_raw, extra_used_round, _, _ = _run_fallback(int(extra_target))
            extra_filtered, _ = _fidelity_filter(extra_raw, minority_df, X_train)
            filtered = (
                pd.concat([filtered, extra_filtered], axis=0, ignore_index=True)
                .drop_duplicates()
                .reset_index(drop=True)
            )
            topup_used = extra_used_round
            no_progress_rounds = 0
            log(
                f"[GEN][TOPUP_SINGLE][ESCALATE] target={extra_target}, "
                f"generated={len(extra_raw)}, kept={len(extra_filtered)}, final={len(filtered)}"
            )

    if topup_used is not None:
        used = f"{used}+TOPUP({topup_used})"

    if len(filtered) < n_samples:
        log(f"[GEN][WARN] single-path top-up exhausted (kept={len(filtered)} < needed={n_samples})")

    if len(filtered) > n_samples:
        filtered = filtered.iloc[:n_samples].reset_index(drop=True)

    disc_auc = _discriminator_auc(minority_df, filtered, random_state=random_state)

    log(
        f"[GEN] requested={requested}, used={used}, generated={len(generated)}, kept={len(filtered)}, "
        f"conditional={gen_is_conditional}, sampling={gen_conditional_sampling}"
    )
    if errors:
        log("[GEN] fallback trace: " + " | ".join(errors))
    if disc_auc is not None:
        log(f"[GEN] discriminator AUC real-vs-synth: {disc_auc:.3f} (higher means easier to distinguish)")

    return GeneratorOutput(
        method_requested=requested,
        method_used=used,
        generated=generated,
        filtered=filtered,
        fidelity_stats=fidelity_stats,
        discriminator_auc=disc_auc,
        gen_is_conditional=gen_is_conditional,
        gen_label_col=label_col,
        gen_conditional_sampling=gen_conditional_sampling,
    )
