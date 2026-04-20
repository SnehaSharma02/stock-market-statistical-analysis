# Stock Market Analysis using Statistics & Machine Learning

## Overview

This project performs **end-to-end analysis of stock market data** using statistical techniques and machine learning models. It is structured into three phases:

- Exploratory Data Analysis (EDA) & Hypothesis Testing
- Feature Optimization using PCA
- Predictive Modelling using Regression & Classification

---

## Key Features

### Phase 1: EDA & Hypothesis Testing

- Daily return calculation
- Descriptive statistics (mean, variance, skewness, kurtosis)
- Visualizations:
  - Price trends
  - Volume analysis
  - Distribution plots
  - Correlation heatmap
- Hypothesis Testing:
  - Independent T-test
  - Mann-Whitney U Test

---

### Phase 2: PCA (Dimensionality Reduction)

- Covariance matrix computation
- Eigenvalues & eigenvectors
- Explained variance analysis
- Scree plot visualization
- Feature space projection

---

### Phase 3: Machine Learning Models

#### Multiple Linear Regression
- Implemented using Normal Equation
- Performance metrics:
  - R² Score
  - RMSE
  - MAE

#### Logistic Regression
- Predicts stock direction (Up/Down)
- Evaluation:
  - Confusion Matrix
  - ROC Curve
  - AUC Score

#### Diagnostics
- Residual analysis
- Normality testing (Shapiro-Wilk)
- Cook's Distance (influential observations)

---

## Dataset

- **Source:** [Kaggle Stock Market Dataset](https://www.kaggle.com/)
- **Example file used:** `ACAMU.csv`

---

## Installation

```bash
pip install -r requirements.txt
```

---

## How to Run

1. Place your stock CSV file in the project folder.
2. Update the filename in the script:

```python
STOCK_FILE = "your_file.csv"
```

3. Run the script:

```bash
python SSMDA_Project_Solution.py
```

---

## Output

The project generates the following visualizations:

| File | Description |
|------|-------------|
| `phase1_eda.png` | EDA charts (price, volume, distribution, correlation) |
| `phase2_pca.png` | PCA scree plot and feature projection |
| `phase3_modelling.png` | Regression/classification results and diagnostics |

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| Python | Core language |
| NumPy | Numerical computations |
| Pandas | Data manipulation |
| Matplotlib | Visualizations |
| SciPy | Statistical tests |
| Scikit-learn | Machine learning models |

---

## Key Insights

- Stock returns exhibit volatility and non-normal distribution
- PCA effectively reduces dimensionality with minimal information loss
- Regression models predict price trends reasonably well
- Classification models provide directional insights

---

## Author

**Sneha Sharma**
