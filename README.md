# MRI Brain Age Prediction

**1st Place Solution** — King's College London Machine Learning Competition

A machine learning pipeline for predicting biological brain age from MRI-derived morphometric features. This project achieved the highest predictive accuracy among all submissions in the cohort, demonstrating the effectiveness of Bayesian Ridge regression with appropriate preprocessing for neuroimaging data.

---

## Overview

Brain age prediction from structural MRI has emerged as a powerful biomarker for assessing brain health and identifying accelerated ageing associated with neurodegenerative diseases. The difference between predicted brain age and chronological age — known as the **brain age gap** — has been linked to cognitive decline, dementia risk, and various neurological conditions.

This project implements a complete machine learning pipeline that:
- Predicts chronological age from 292 MRI-derived brain morphometry features
- Handles heterogeneous data from multiple scanner field strengths (1.5T and 3T)
- Accounts for diagnostic variability (healthy controls, MCI, and Alzheimer's disease)
- Achieves a mean absolute error of **4.47 years** with robust generalisation

The winning model uses **Bayesian Ridge regression** with **PowerTransformer** preprocessing, selected through systematic comparison against alternative approaches including Lasso regression with Optuna hyperparameter optimisation.

---

## Data

| Property | Value |
|----------|-------|
| **Participants** | 1,330 individuals |
| **Diagnoses** | Healthy Controls, Mild Cognitive Impairment (MCI), Alzheimer's Disease (AD) |
| **Features** | 292 MRI-derived morphometric measures |
| **Scanner Field Strength** | Mixed 1.5T and 3T acquisitions |
| **Target Variable** | Chronological age |

The dataset presents several challenges typical of real-world neuroimaging studies:
- **Heterogeneous acquisition parameters** — Different scanner field strengths introduce systematic variations in feature values
- **Diagnostic confounds** — Neurodegenerative conditions affect brain structure independently of age
- **Class imbalance** — Unequal representation across diagnostic categories

These challenges were addressed through stratified sampling that preserved the joint distribution of age, diagnosis, and field strength across train/test splits.

---

## Methods

### Exploratory Analysis

The `exploration.ipynb` notebook documents the complete model selection process, including:
- Feature distribution analysis and outlier detection
- Correlation analysis between features and age
- Comparison of multiple regression algorithms
- Preprocessing strategy evaluation
- Cross-validation framework design

### Data Preprocessing

**Stratified Sampling:**
- Age discretised into 13 quantile-based bins
- Stratification key combining age bin, diagnosis, and field strength
- 80/20 train/lockbox split preserving joint distribution

**Feature Scaling:**
- **Winning model:** PowerTransformer (Yeo-Johnson) — handles non-Gaussian distributions and stabilises variance
- **Alternative model:** RobustScaler — resistant to outliers using median and IQR

### Model Architectures

Two regression pipelines were developed and compared:

#### 1. Bayesian Ridge + PowerTransformer (Winning Model)

```python
Pipeline([
    ('scaler', PowerTransformer()),
    ('model', BayesianRidge())
])
```

**Rationale:** Bayesian Ridge regression provides automatic regularisation through probabilistic priors on the regression coefficients, eliminating the need for hyperparameter tuning while maintaining robust performance. The PowerTransformer normalises feature distributions, improving model assumptions.

#### 2. Robust Lasso + RobustScaler (Alternative)

```python
Pipeline([
    ('scaler', RobustScaler()),
    ('model', Lasso(alpha=optimised))
])
```

**Rationale:** Lasso regression performs implicit feature selection through L1 regularisation. Hyperparameters were optimised using Optuna with 1,000 trials maximising cross-validation MAE.

### Evaluation Strategy

- **5-fold cross-validation** on training set for model selection
- **Held-out lockbox set** (20%) for final unbiased evaluation
- **Metrics:** Mean Absolute Error (MAE), Mean Squared Error (MSE), R² coefficient of determination

---

## Results

### Model Comparison

| Model | CV MAE (years) | CV R² | Lockbox MAE (years) | Lockbox R² |
|-------|----------------|-------|---------------------|------------|
| **Bayesian Ridge + PowerTransformer** | **4.47** | 0.379 | **4.52** | **0.434** |
| Robust Lasso + RobustScaler | 4.57 | 0.368 | 4.65 | 0.405 |

### Key Findings

1. **Bayesian Ridge outperformed Lasso** despite the latter's hyperparameter optimisation, suggesting that the automatic regularisation of Bayesian Ridge is well-suited to this high-dimensional neuroimaging data.

2. **PowerTransformer improved performance** compared to RobustScaler, indicating that normalising feature distributions provides greater benefit than outlier resistance for this dataset.

3. **Stratified sampling was critical** — preliminary experiments without stratification showed significant performance degradation due to distribution shift between training and test sets.

4. **The brain age gap is meaningful** — The ~4.5 year MAE is consistent with state-of-the-art brain age models in the literature, and the R² of 0.43 indicates substantial predictive signal in the morphometric features.

---

## Skills, Techniques & Packages

### Machine Learning

| Technique | Description |
|-----------|-------------|
| Bayesian Ridge Regression | Probabilistic linear regression with automatic regularisation via conjugate priors |
| Lasso Regression (L1) | Sparse linear regression with implicit feature selection |
| K-Fold Cross-Validation | Robust model evaluation with stratified sampling |
| Hyperparameter Optimisation | Bayesian optimisation via Optuna (1,000 trials) |
| Feature Scaling | PowerTransformer (Yeo-Johnson), RobustScaler |

### Model Interpretation

| Technique | Description |
|-----------|-------------|
| SHAP Values | Shapley additive explanations for feature contribution analysis |
| Feature Importance | Lasso coefficient magnitudes for feature ranking |
| Residual Analysis | Diagnostic plots for model assumption validation |

### Python Packages

| Package | Purpose |
|---------|---------|
| `scikit-learn` | Core ML framework — models, preprocessing, evaluation |
| `optuna` | Hyperparameter optimisation with Bayesian search |
| `pandas` | Data manipulation and analysis |
| `numpy` | Numerical computation |
| `matplotlib` | Visualisation |
| `seaborn` | Statistical graphics |
| `shap` | Model interpretation via Shapley values |
| `tabulate` | Formatted results tables |

---

## Repository Structure

```
.
├── README.md                      # This file
├── LICENSE                        # MIT License
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
├── brain_age_bayesian_ridge.py    # Winning model (1st place)
├── brain_age_robust_lasso.py      # Alternative Lasso model
├── exploration.ipynb              # Exploratory analysis & model selection
├── presentation.pptm              # Project presentation slides
└── data/
    ├── training_validation.csv    # Training dataset (1,330 participants)
    └── test.csv                   # Held-out test features
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- pip or conda for package management

### Installation

```bash
git clone https://github.com/albanana321/mri-brain-age-prediction.git
cd mri-brain-age-prediction
pip install -r requirements.txt
```

### Running the Winning Model

```bash
# Set data path (optional - defaults to ./data)
export BRAIN_AGE_DATA="./data"
export BRAIN_AGE_OUTPUT="./output"

# Run the model
python brain_age_bayesian_ridge.py
```

**Expected output:**
```
Cross-Validation Results:
+--------+-------+
| Metric | Value |
+--------+-------+
| CV MAE | 4.47  |
| CV MSE | 31.67 |
| CV R2  | 0.379 |
+--------+-------+

Lockbox Evaluation:
+-------------+-------+
| Metric      | Value |
+-------------+-------+
| Lockbox MAE | 4.52  |
| Lockbox MSE | 30.88 |
| Lockbox R2  | 0.434 |
+-------------+-------+
```

### Running the Alternative Model

```bash
python brain_age_robust_lasso.py
```

**Note:** The Lasso model runs Optuna optimisation with 1,000 trials, which may take several minutes. Progress is displayed during execution.

### Exploring the Analysis

Open `exploration.ipynb` in Jupyter to review the complete exploratory data analysis and model selection process:

```bash
jupyter notebook exploration.ipynb
```

---

## Future Directions

- **Deep learning approaches** — Investigate neural network architectures for potentially improved feature learning
- **Multi-site harmonisation** — Apply ComBat or similar methods to reduce scanner-related variance
- **Longitudinal prediction** — Extend to predict rate of brain ageing over time
- **Clinical validation** — Assess brain age gap as a biomarker for cognitive outcomes

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## Author

**Alban Malaj**

*King's College London — Machine Learning, Year 4*
