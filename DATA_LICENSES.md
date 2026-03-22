# Dataset provenance and licensing notes

This repository contains code and also includes local CSV copies of two datasets used by the standalone MAGA experiment:

- `datasets/openml_diabetes.csv`
- `datasets/nhanes_derived_diabetes_subset_2000.csv`

## Important distinction

The `LICENSE` file in this folder applies to the **software/code** only.
It does **not** automatically relicense the bundled datasets.

Dataset files remain subject to the terms, provenance, and any restrictions of their original sources and of any derivative-data preparation process used to create the local copies in this repository.

## Included datasets

### 1. `openml_diabetes.csv`

This file is a local CSV copy derived from the dataset accessed in the original project through:

- `openml::diabetes`

Users should verify the original OpenML dataset page, source provenance, and any upstream terms or attribution requirements before redistributing this file independently of the code.

### 2. `nhanes_derived_diabetes_subset_2000.csv`

This file is a local derived subset used in the original MAGA experiment and corresponds to the project dataset identifier:

- `local::nhanes-derived-diabetes-subset-2000`

Because this is a derived dataset artifact, users should treat it as subject to the provenance and usage conditions of the underlying source data and of the derivation pipeline used to create the subset.

## Recommendation for redistribution

If you plan to publish this repository publicly, the safest practice is:

1. keep the code under the MIT License,
2. keep this dataset notice with the repository,
3. verify upstream redistribution rights for each dataset, and
4. if needed, replace bundled dataset files with reproducible download/preparation instructions instead of redistributing the data directly.

## No additional dataset warranty

The dataset files are provided for research and reproducibility convenience only, without any additional warranty, representation, or relicensing by the authors of this repository.
