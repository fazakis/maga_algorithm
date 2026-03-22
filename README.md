# MAGA — Minority class Augmentation with Generative Approach

This repository contains the standalone implementation of the algorithm described in the manuscript:

> **MAGA: A Controlled Minority-Class Generative-Augmentation Framework with Fairness-Aware Selection for Imbalanced Diabetes Tabular Classification**

MAGA is a controlled minority-class generative augmentation workflow rather than a new generator. It combines four operational controls in one pipeline: candidate generation, fidelity-based acceptance filtering, adaptive top-up toward target coverage, and fairness-aware model/threshold selection via Composite Validation Utility (CVU / $J_{\mathrm{VAL}}$).

This folder is the standalone GitHub-oriented extraction of that MAGA experiment.

## Scope

This package intentionally keeps only the code paths needed for the experiment family driven by:

```bash
python -m maga_algorithm \
  --oversamplers SMOTE,ADASYN,BORDERLINE_SMOTE,SVM_SMOTE,KMEANS_SMOTE,RANDOM_OVER_SAMPLER,SMOTE_BORDERLINE2 \
  --gen-method GREAT \
  --datasets openml::diabetes,local::nhanes-derived-diabetes-subset-2000 \
  --seeds 42 \
  --ratios 0.5 \
  --epochs 300 \
  --models RandomForest,LogReg,HistGB,DecisionTree,GaussianNB,SVC_rbf_cal \
  --enable-fairness \
  --lambda4 0.2
```

Supported generator methods remain:
- `GREAT`
- `CTGAN`
- `TVAE`
- `COPULA` (alias of `GAUSSIAN_COPULA`)
- `GAUSSIAN_COPULA`

All datasets, resources, code, and outputs live under this folder.

## Layout

- `datasets/` – local CSV copies of the two benchmark datasets
- `resources/sensitive_lookup.yaml` – slim fairness lookup for these datasets only
- `results/full/` – generated outputs (`results_candidates_full.csv`, `results_selected_full.csv`, `results_best_gen_full.csv`, summaries, logs, report)
- `maga_algorithm.py` – standalone experiment entrypoint

## Install

Recommended Python version: **Python 3.12**

Create an environment and install:

```bash
# optional but recommended
python -m venv .venv
source .venv/bin/activate

# mandatory
pip install -r requirements.txt
```

## Run

From the repo root, running with no parameters defaults to:

```bash
python -m maga_algorithm \
  --oversamplers SMOTE,ADASYN,BORDERLINE_SMOTE,SVM_SMOTE,KMEANS_SMOTE,RANDOM_OVER_SAMPLER,SMOTE_BORDERLINE2 \
  --gen-method GREAT \
  --datasets openml::diabetes,local::nhanes-derived-diabetes-subset-2000 \
  --seeds 42 \
  --ratios 0.5 \
  --epochs 300 \
  --models RandomForest,LogReg,HistGB,DecisionTree,GaussianNB,SVC_rbf_cal \
  --enable-fairness \
  --lambda4 0.2
```

So this is now equivalent:

```bash
python -m maga_algorithm
```

## Cleanup

To remove generated run artifacts and common cache directories under `maga_algorithm/`:

```bash
python -m maga_algorithm --cleanup
```

This deletes generated files under `results/` (while keeping `.gitkeep`) and removes common cache folders such as `__pycache__/`, `.pytest_cache/`, `.mypy_cache/`, and `.ruff_cache/`.
