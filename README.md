# Machine Learning for Stormwater Monitoring

An exploratory supervised machine learning project investigating water-level forecasting and equipment fault prediction using tabular environmental and infrastructure measurements. The project demonstrates data preparation, reusable scikit-learn pipelines, model comparison, hyperparameter tuning and evaluation of regression and classification models.

This is an archived **code-only portfolio** version of work developed during a Data Science and Machine Learning module.

> **Data access and reproducibility:** The original assessment materials, supplied dataset, saved outputs, figures and numerical findings are not distributed. The notebook therefore cannot run end-to-end from this repository alone.

## Project scope

| Problem | Approach | Evaluation implemented |
| --- | --- | --- |
| Water-level forecasting | Mean baseline, Elastic Net, decision tree and random forest regressors | MAE, MSE, RMSE, R² |
| Equipment fault prediction | Majority-class baseline, k-nearest neighbours and random forest classifiers | Accuracy, precision, recall, F1, ROC-AUC |
| Feature analysis | Cross-validated permutation importance | Mean and variability across folds |
| Model sensitivity | Comparison across training subsets | Fold-level MSE and its variation |

The notebook is an exploratory implementation, not a deployed monitoring service or validated physical forecasting model.

## Methodology

### Data preparation

- Inspect data types, missingness, duplicates, distributions and potential invalid values.
- Separate numerical and categorical variables.
- Filter invalid measurements and apply selected transformations to skewed features.
- Use median imputation and standardisation for numerical columns, and most-frequent imputation and one-hot encoding for categorical columns.
- Assemble preprocessing and estimators into reusable scikit-learn pipelines.

Model evaluation uses cross-validation on the training partition. 

### Regression

The regression workflow uses a mean-prediction baseline and compares regularised linear regression with tree-based estimators. It includes five-fold cross-validation, validation-fold permutation importance, randomised hyperparameter search for random forest regression, and held-out error metrics.

An additional experiment compares cross-validation errors using different training subsets for Elastic Net and random forest models. This is a sensitivity exercise rather than a controlled learning-curve experiment.

### Classification

The classification workflow uses a stratified split, a majority-class baseline and a comparison of k-nearest neighbours and random forest classifiers. The hyperparameter search for KNN prioritises recall because missed faults may have higher consequences than unnecessary inspections. It measures accuracy, precision, recall, F1 and ROC-AUC, and includes code for out-of-fold ROC curves and a confusion matrix.

Accuracy alone is not sufficient to assess an imbalanced fault-prediction problem. Precision, recall and the decision threshold must be considered together. A calibrated threshold or full operational cost optimisation is not implemented here.

## Repository contents

| File | Description |
| --- | --- |
| [stormwater_ml.ipynb](stormwater_ml.ipynb) | Code-only experimental notebook, with original model comparisons and most implementation comments retained |
| [requirements.txt](requirements.txt) | Python dependencies for running the notebook with authorised data |
| [.gitignore](.gitignore) | Excludes data, generated model files, outputs and local environments |

## Running locally

The notebook can be inspected directly in GitHub without running it. To install the environment locally, use Python 3.11 or 3.12 and run the following in the repository directory:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell (use instead)
# .venv\Scripts\Activate.ps1
```

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Open the notebook and select the environment's Python kernel.

## Limitations and future work

- **Reproducibility:** No dataset or measured results are available for independent verification. The repository demonstrates implementation and experimental methodology, not benchmark performance.
- **Generalisation:** The original row-level splitting strategy may not measure performance across new catchments, equipment units or future periods. Grouped or chronological splitting would be appropriate where related or temporally structured observations exist.
- **Leakage and feature selection:** Identifier-like features, feature availability at prediction time, duplicate records and preprocessing choices require further auditing. Some preprocessing and feature-selection choices were made in the exploratory training workflow rather than within nested cross-validation. Reduced-feature transformer construction is retained, but the full controlled ablation was not completed.
- **Data cleaning:** Dropping invalid rows may exclude difficult cases; operational predictions would require explicit missing-data and validation policies.
- **Subset experiments:** Cross-validation error variability across different subsets is not the same as stability of individual predictions across repeated fits.
- **Decision costs:** Recall-oriented model tuning does not replace calibrated probabilities, validation-based decision thresholds and deployment-specific cost analysis.

Potential future extensions include an independent reproducible dataset, group-aware validation, controlled feature ablations and comparison of data-driven forecasts with physics-based numerical models.
