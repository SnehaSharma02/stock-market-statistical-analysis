"""
=============================================================================
MAHARAJA AGRASEN INSTITUTE OF TECHNOLOGY
Subject: Statistics, Statistical Modelling and Data Analytics (DA-304T)
Semester: 6 | Year: 2025-26
=============================================================================

COMPLETE PROJECT SOLUTION
Stock Market Dataset Analysis

HOW TO RUN:
  1. Download any stock CSV from:
       https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset
     (e.g., AAPL.csv or any other stock file from the 'stocks' folder)
  2. Place it in the same directory as this script.
  3. Run:  python SSMDA_Project_Solution.py
  4. Edit the STOCK_FILE variable below to match your filename.
=============================================================================
"""

# ─── IMPORTS ────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (mean_squared_error, r2_score,
                             classification_report, confusion_matrix,
                             ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ─── CONFIGURATION ──────────────────────────────────────────────────────────
STOCK_FILE = "ACAMU.csv"          
STOCK_NAME = "ACAMU (Acamar Partners Acquisition Corp. - Units)"
PLOT_STYLE = "seaborn-v0_8-darkgrid"
plt.style.use(PLOT_STYLE)

# ============================================================================
#  HELPER: Pretty Section Banner
# ============================================================================
def banner(title, char="═"):
    w = 72
    print(f"\n{char*w}")
    print(f"  {title}")
    print(f"{char*w}")

# ============================================================================
#  DATA LOADING
# ============================================================================
banner("LOADING DATASET")
df = pd.read_csv(STOCK_FILE, parse_dates=["Date"])
df.sort_values("Date", inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"Stock     : {STOCK_NAME}")
print(f"Records   : {len(df)}")
print(f"Date range: {df['Date'].min().date()} → {df['Date'].max().date()}")
print("\nFirst 5 rows:")
print(df.head())
print("\nData types:\n", df.dtypes)
print("\nNull values:\n", df.isnull().sum())

# ============================================================================
#  PHASE 1 — EXPLORATORY DATA ANALYSIS & HYPOTHESIS TESTING
# ============================================================================
banner("PHASE 1 — EDA & HYPOTHESIS TESTING", "═")

# ── 1.1  DATA PREPARATION ───────────────────────────────────────────────────
print("\n[1.1] Data Preparation")

# Daily Return = percentage change in Adj Close from previous day
df["Daily_Return"] = df["Adj Close"].pct_change() * 100

# Target_Next_Day_Close = next day's Adj Close (shift Adj Close back by 1 row)
df["Target_Next_Day_Close"] = df["Adj Close"].shift(-1)

# Direction column for logistic regression (1 = up, 0 = down)
df["Direction"] = (df["Target_Next_Day_Close"] > df["Adj Close"]).astype(int)

# Drop rows with NaN introduced by pct_change / shift
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

print("  ✔ Daily_Return column created")
print("  ✔ Target_Next_Day_Close column created")
print("  ✔ Direction column created (1 = up, 0 = down)")
print(f"  ✔ Working dataset: {len(df)} rows after dropping NaNs")
print(df[["Date", "Adj Close", "Daily_Return",
          "Target_Next_Day_Close", "Direction"]].head(10))

# ── 1.2  DESCRIPTIVE STATISTICS ─────────────────────────────────────────────
print("\n[1.2] Descriptive Statistics")

for col in ["Volume", "Daily_Return"]:
    mean_val = df[col].mean()
    var_val  = df[col].var()          # sample variance (ddof=1)
    std_val  = df[col].std()          # sample std dev
    med_val  = df[col].median()
    sk_val   = df[col].skew()
    ku_val   = df[col].kurt()
    print(f"\n  {col}:")
    print(f"    Mean              = {mean_val:>15.4f}")
    print(f"    Variance          = {var_val:>15.4f}")
    print(f"    Std Deviation     = {std_val:>15.4f}")
    print(f"    Median            = {med_val:>15.4f}")
    print(f"    Skewness          = {sk_val:>15.4f}")
    print(f"    Kurtosis (excess) = {ku_val:>15.4f}")

# ── 1.3  VISUALIZATION ──────────────────────────────────────────────────────
print("\n[1.3] Generating Visualizations …")

fig, axes = plt.subplots(3, 2, figsize=(16, 14))
fig.suptitle(f"Phase 1 — EDA: {STOCK_NAME}", fontsize=16, fontweight="bold")

# (a) Adj Close time-series
ax = axes[0, 0]
ax.plot(df["Date"], df["Adj Close"], linewidth=1.2, color="#1f77b4")
ax.set_title("Adjusted Close Price over Time")
ax.set_xlabel("Date")
ax.set_ylabel("Adj Close (USD)")
ax.tick_params(axis="x", rotation=30)

# (b) Volume time-series
ax = axes[0, 1]
ax.bar(df["Date"], df["Volume"], width=1.5, color="#ff7f0e", alpha=0.7)
ax.set_title("Trading Volume over Time")
ax.set_xlabel("Date")
ax.set_ylabel("Volume")
ax.tick_params(axis="x", rotation=30)

# (c) Daily Return distribution
ax = axes[1, 0]
ax.hist(df["Daily_Return"], bins=80, color="#2ca02c", edgecolor="white",
        density=True, alpha=0.8)
mu, sigma = df["Daily_Return"].mean(), df["Daily_Return"].std()
x = np.linspace(df["Daily_Return"].min(), df["Daily_Return"].max(), 300)
ax.plot(x, stats.norm.pdf(x, mu, sigma), "r-", linewidth=2, label="Normal PDF")
ax.axvline(mu, color="black", linestyle="--", linewidth=1, label=f"Mean={mu:.3f}")
ax.set_title("Distribution of Daily Returns")
ax.set_xlabel("Daily Return (%)")
ax.set_ylabel("Density")
ax.legend()

# (d) Box-plot: Volume by Direction
ax = axes[1, 1]
up_vol   = df.loc[df["Direction"] == 1, "Volume"]
down_vol = df.loc[df["Direction"] == 0, "Volume"]
ax.boxplot([up_vol, down_vol], labels=["Up Days", "Down Days"],
           patch_artist=True,
           boxprops=dict(facecolor="#aec7e8"),
           medianprops=dict(color="red", linewidth=2))
ax.set_title("Volume on Up Days vs Down Days")
ax.set_ylabel("Volume")

# (e) Rolling 30-day std of Daily Return (volatility proxy)
ax = axes[2, 0]
rolling_vol = df["Daily_Return"].rolling(30).std()
ax.plot(df["Date"], rolling_vol, color="#9467bd", linewidth=1.2)
ax.set_title("30-Day Rolling Volatility (Std of Daily Return)")
ax.set_xlabel("Date")
ax.set_ylabel("Rolling Std Dev (%)")
ax.tick_params(axis="x", rotation=30)

# (f) Correlation heat-map (numeric columns)
ax = axes[2, 1]
num_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume",
            "Daily_Return"]
corr = df[num_cols].corr()
im   = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(num_cols)))
ax.set_yticks(range(len(num_cols)))
ax.set_xticklabels(num_cols, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(num_cols, fontsize=8)
for i in range(len(num_cols)):
    for j in range(len(num_cols)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                ha="center", va="center", fontsize=7,
                color="white" if abs(corr.iloc[i, j]) > 0.5 else "black")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_title("Correlation Matrix")

plt.tight_layout()
plt.savefig("phase1_eda.png", dpi=150, bbox_inches="tight")
plt.show()
print("  ✔ Figure saved: phase1_eda.png")

# ── 1.4  HYPOTHESIS TESTING ─────────────────────────────────────────────────
print("\n[1.4] Hypothesis Testing — Volume on Up vs Down Days")
print("  H₀: Mean trading volume is the same on up days and down days.")
print("  H₁: Mean trading volume is significantly different on up days vs down days.")

up_vol   = df.loc[df["Direction"] == 1, "Volume"]
down_vol = df.loc[df["Direction"] == 0, "Volume"]

print(f"\n  Up-day   volume — n={len(up_vol)}, "
      f"mean={up_vol.mean():,.0f}, std={up_vol.std():,.0f}")
print(f"  Down-day volume — n={len(down_vol)}, "
      f"mean={down_vol.mean():,.0f}, std={down_vol.std():,.0f}")

# Levene's test for equal variances
levene_stat, levene_p = stats.levene(up_vol, down_vol)
equal_var = levene_p > 0.05
print(f"\n  Levene's test — stat={levene_stat:.4f}, p={levene_p:.4f} "
      f"→ Equal variances: {equal_var}")

# Welch's / Student's t-test
t_stat, p_val = stats.ttest_ind(up_vol, down_vol, equal_var=equal_var)
alpha = 0.05
print(f"\n  Independent t-test (equal_var={equal_var}):")
print(f"    t-statistic = {t_stat:.4f}")
print(f"    p-value     = {p_val:.6f}")
print(f"    α           = {alpha}")
if p_val < alpha:
    print("  ✔ REJECT H₀  — Volume IS significantly different on up vs down days.")
else:
    print("  ✗ FAIL TO REJECT H₀ — No significant difference in volume.")

# Mann-Whitney U (non-parametric alternative — good for skewed volume)
u_stat, mw_p = stats.mannwhitneyu(up_vol, down_vol, alternative="two-sided")
print(f"\n  Mann-Whitney U test (non-parametric):")
print(f"    U-statistic = {u_stat:.0f}")
print(f"    p-value     = {mw_p:.6f}")
if mw_p < alpha:
    print("  ✔ REJECT H₀ (non-parametric) — Volume differs significantly.")
else:
    print("  ✗ FAIL TO REJECT H₀ (non-parametric).")

# ============================================================================
#  PHASE 2 — FEATURE OPTIMIZATION VIA EIGENVECTORS (PCA)
# ============================================================================
banner("PHASE 2 — FEATURE OPTIMIZATION VIA EIGENVECTORS", "═")

features_pca = ["Open", "High", "Low", "Volume"]
X_pca = df[features_pca].values.astype(float)

# ── 2.1  COVARIANCE MATRIX ──────────────────────────────────────────────────
print("\n[2.1] Covariance Matrix")
# ddof=1 for sample covariance
cov_matrix = np.cov(X_pca.T, ddof=1)
cov_df = pd.DataFrame(cov_matrix, index=features_pca, columns=features_pca)
print(cov_df.to_string())

# ── 2.2  EIGENVALUES & EIGENVECTORS ─────────────────────────────────────────
print("\n[2.2] Eigenvalues & Eigenvectors")
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

# Sort by descending eigenvalue
idx = np.argsort(eigenvalues)[::-1]
eigenvalues  = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]   # each COLUMN is an eigenvector

# Explained variance ratio
total_var      = eigenvalues.sum()
explained_var  = eigenvalues / total_var * 100
cumulative_var = np.cumsum(explained_var)

print(f"\n  {'PC':<6} {'Eigenvalue':>14} {'Explained Var %':>16} "
      f"{'Cumulative %':>14}")
print("  " + "-"*52)
for i, (ev, exp, cum) in enumerate(zip(eigenvalues, explained_var,
                                        cumulative_var)):
    print(f"  PC{i+1:<4} {ev:>14.4f} {exp:>15.2f}% {cum:>13.2f}%")

print("\n  Eigenvectors (columns = principal components):")
ev_df = pd.DataFrame(eigenvectors, index=features_pca,
                     columns=[f"PC{i+1}" for i in range(len(features_pca))])
print(ev_df.round(4).to_string())

# ── 2.3  BASIS & DIMENSION REDUCTION EXPLANATION ────────────────────────────
print("\n[2.3] Basis and Dimension Analysis")
pc1_eigvec = eigenvectors[:, 0]
print(f"\n  PC1 (largest variance) Eigenvector:")
for feat, val in zip(features_pca, pc1_eigvec):
    print(f"    {feat:<8}: {val:+.4f}")
print(f"\n  PC1 explains {explained_var[0]:.2f}% of total variance.")
n_components_95 = int(np.searchsorted(cumulative_var, 95.0)) + 1
print(f"  {n_components_95} PC(s) needed to explain ≥ 95% of variance "
      f"({cumulative_var[n_components_95-1]:.2f}%).")
print("""
  Interpretation:
  ─────────────────────────────────────────────────────────────────────
  • The covariance matrix captures how Open, High, Low and Volume move
    together.  High correlations among price columns are "collapsed"
    into a single principal component (PC1).
  • PC1 represents the dominant "price level" direction in feature
    space — the single linear combination of the original 4 variables
    that retains the most information.
  • By projecting the data onto the top k eigenvectors (basis vectors),
    we reduce the 4-dimensional space to k dimensions while discarding
    only noise / redundant variance.
  • This de-correlated, lower-dimensional representation is numerically
    more stable and prevents multicollinearity in downstream regression.
  ─────────────────────────────────────────────────────────────────────
""")

# Project data onto principal components
X_pca_scaled = X_pca - X_pca.mean(axis=0)   # mean-center
X_projected   = X_pca_scaled @ eigenvectors  # n × 4 projected scores

# ── 2.4  PHASE 2 PLOTS ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Phase 2 — Eigenvector / PCA Analysis", fontsize=14,
             fontweight="bold")

# (a) Covariance heat-map
ax = axes[0]
im = ax.imshow(cov_matrix, cmap="YlOrRd")
ax.set_xticks(range(4)); ax.set_yticks(range(4))
ax.set_xticklabels(features_pca, rotation=45, ha="right")
ax.set_yticklabels(features_pca)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{cov_matrix[i,j]:.2e}", ha="center", va="center",
                fontsize=7, color="white" if cov_matrix[i,j] > cov_matrix.max()*0.5
                else "black")
plt.colorbar(im, ax=ax, fraction=0.046)
ax.set_title("Covariance Matrix Heat-map")

# (b) Scree plot
ax = axes[1]
pcs = [f"PC{i+1}" for i in range(4)]
bars = ax.bar(pcs, explained_var, color="#1f77b4", edgecolor="white",
              label="Explained Var %")
ax2 = ax.twinx()
ax2.plot(pcs, cumulative_var, "ro-", linewidth=2, label="Cumulative %")
ax2.set_ylabel("Cumulative Explained Variance (%)")
ax2.set_ylim(0, 110)
ax.set_ylabel("Explained Variance (%)")
ax.set_title("Scree Plot — Eigenvalue Decomposition")
ax.legend(loc="upper left"); ax2.legend(loc="center right")

# (c) PC1 vs PC2 scatter
ax = axes[2]
up_mask   = df["Direction"] == 1
down_mask = df["Direction"] == 0
ax.scatter(X_projected[up_mask,   0], X_projected[up_mask,   1],
           s=5, alpha=0.4, color="green", label="Up")
ax.scatter(X_projected[down_mask, 0], X_projected[down_mask, 1],
           s=5, alpha=0.4, color="red",   label="Down")
ax.set_xlabel("PC1 Score")
ax.set_ylabel("PC2 Score")
ax.set_title("Data Projected onto PC1–PC2 Space")
ax.legend()

plt.tight_layout()
plt.savefig("phase2_pca.png", dpi=150, bbox_inches="tight")
plt.show()
print("  ✔ Figure saved: phase2_pca.png")

# ============================================================================
#  PHASE 3 — STATISTICAL MODELLING & DIAGNOSTICS
# ============================================================================
banner("PHASE 3 — STATISTICAL MODELLING & DIAGNOSTICS", "═")

# Feature & target setup
FEATURES = ["Open", "High", "Low", "Volume"]
TARGET   = "Target_Next_Day_Close"

X = df[FEATURES].values
y = df[TARGET].values
y_dir = df["Direction"].values

# Train-test split (80 / 20, time-ordered — NO shuffle)
split_idx = int(len(X) * 0.80)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]
y_dir_train, y_dir_test = y_dir[:split_idx], y_dir[split_idx:]
dates_test = df["Date"].values[split_idx:]

print(f"\n  Train set: {len(X_train)} rows | Test set: {len(X_test)} rows")

# ── 3.1  MULTIPLE LINEAR REGRESSION — Normal Equations ──────────────────────
print("\n[3.1] Multiple Linear Regression (Normal Equation / Least Squares)")
print("  β = (XᵀX)⁻¹ Xᵀy")

# Add bias column
ones   = np.ones((len(X_train), 1))
X_aug  = np.hstack([ones, X_train])

# Normal equation: β = (XᵀX)⁻¹ Xᵀy
XtX    = X_aug.T @ X_aug
Xty    = X_aug.T @ y_train
beta   = np.linalg.inv(XtX) @ Xty

print(f"\n  Regression Coefficients (via Normal Equation):")
print(f"    Intercept : {beta[0]:>14.6f}")
for feat, coef in zip(FEATURES, beta[1:]):
    print(f"    {feat:<9} : {coef:>14.6f}")

# Predictions
ones_test = np.ones((len(X_test), 1))
X_aug_test = np.hstack([ones_test, X_test])
y_pred_ols = X_aug_test @ beta

# Metrics
mse   = mean_squared_error(y_test, y_pred_ols)
rmse  = np.sqrt(mse)
r2    = r2_score(y_test, y_pred_ols)
mae   = np.mean(np.abs(y_test - y_pred_ols))

print(f"\n  Test-set Performance:")
print(f"    R²   = {r2:.6f}")
print(f"    MSE  = {mse:.4f}")
print(f"    RMSE = {rmse:.4f}")
print(f"    MAE  = {mae:.4f}")

# ── Verify with sklearn ──────────────────────────────────────────────────────
lr_sk = LinearRegression()
lr_sk.fit(X_train, y_train)
y_pred_sk = lr_sk.predict(X_test)
r2_sk = r2_score(y_test, y_pred_sk)
print(f"\n  Sklearn verification — R² = {r2_sk:.6f}  (should match above)")

# ── 3.2  REGRESSION DIAGNOSTICS ─────────────────────────────────────────────
print("\n[3.2] Regression Diagnostics")

residuals = y_test - y_pred_ols

# Residual stats
print(f"  Residual mean : {residuals.mean():.4f}  (ideally ≈ 0)")
print(f"  Residual std  : {residuals.std():.4f}")
print(f"  Residual range: [{residuals.min():.2f}, {residuals.max():.2f}]")

# Shapiro-Wilk on a random sample of residuals (max 5000)
sample_res = residuals[:5000] if len(residuals) > 5000 else residuals
sw_stat, sw_p = stats.shapiro(sample_res)
print(f"\n  Shapiro-Wilk normality test on residuals:")
print(f"    W={sw_stat:.4f}, p={sw_p:.4e}")
print("    Residuals appear", "NORMAL" if sw_p > 0.05 else "NON-NORMAL",
      f"at α=0.05")

# Influence diagnostics — Cook's Distance (approximate)
n, p = len(X_aug), X_aug.shape[1]
H = X_aug @ np.linalg.inv(XtX) @ X_aug.T  # Hat matrix (train set)
h_ii_train = np.diag(H)
residuals_train = y_train - (X_aug @ beta)
mse_train = np.mean(residuals_train ** 2)
# Cook's D for training observations
with np.errstate(divide="ignore", invalid="ignore"):
    cooks_d = (residuals_train**2 / (p * mse_train)) * \
              (h_ii_train / (1 - h_ii_train)**2)
cooks_d = np.nan_to_num(cooks_d)

threshold_cooks = 4 / n
n_influential   = (cooks_d > threshold_cooks).sum()
print(f"\n  Cook's Distance threshold (4/n = {threshold_cooks:.4f}):")
print(f"    Influential observations: {n_influential} / {n} "
      f"({100*n_influential/n:.1f}%)")
top5_idx = np.argsort(cooks_d)[-5:][::-1]
print("    Top-5 most influential training rows:")
for idx_ in top5_idx:
    d = df.iloc[idx_]
    print(f"      Row {idx_:>5} | Date: {str(d['Date'])[:10]} | "
          f"Cook's D: {cooks_d[idx_]:.4f}")

# ── 3.3  LOGISTIC REGRESSION ────────────────────────────────────────────────
print("\n[3.3] Logistic Regression — Predict Next-Day Direction (Up/Down)")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_s, y_dir_train)
y_dir_pred       = log_reg.predict(X_test_s)
y_dir_pred_proba = log_reg.predict_proba(X_test_s)[:, 1]

print("\n  Logistic Regression Coefficients:")
print(f"    Intercept: {log_reg.intercept_[0]:.6f}")
for feat, coef in zip(FEATURES, log_reg.coef_[0]):
    print(f"    {feat:<9}: {coef:>10.6f}")

print("\n  Classification Report:")
print(classification_report(y_dir_test, y_dir_pred,
                             target_names=["Down (0)", "Up (1)"]))

# ── 3.4  PHASE 3 PLOTS ──────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14))
fig.suptitle(f"Phase 3 — Statistical Modelling: {STOCK_NAME}",
             fontsize=15, fontweight="bold")
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# (a) Actual vs Predicted (time)
ax = fig.add_subplot(gs[0, :])
ax.plot(dates_test, y_test,     label="Actual",    linewidth=1.5,
        color="#1f77b4")
ax.plot(dates_test, y_pred_ols, label="Predicted", linewidth=1.2,
        color="#ff7f0e", linestyle="--")
ax.set_title(f"MLR — Actual vs Predicted Next-Day Close  (R²={r2:.4f})")
ax.set_xlabel("Date")
ax.set_ylabel("Price (USD)")
ax.legend()
ax.tick_params(axis="x", rotation=30)

# (b) Scatter: Actual vs Predicted
ax = fig.add_subplot(gs[1, 0])
ax.scatter(y_test, y_pred_ols, s=8, alpha=0.5, color="#9467bd")
lo, hi = min(y_test.min(), y_pred_ols.min()), max(y_test.max(), y_pred_ols.max())
ax.plot([lo, hi], [lo, hi], "r--", linewidth=2, label="Perfect fit")
ax.set_xlabel("Actual")
ax.set_ylabel("Predicted")
ax.set_title("Actual vs Predicted (scatter)")
ax.legend()

# (c) Residuals vs Fitted
ax = fig.add_subplot(gs[1, 1])
ax.scatter(y_pred_ols, residuals, s=8, alpha=0.5, color="#2ca02c")
ax.axhline(0, color="red", linestyle="--", linewidth=1.5)
ax.set_xlabel("Fitted Values")
ax.set_ylabel("Residuals")
ax.set_title("Residuals vs Fitted Values")

# (d) Residual Histogram
ax = fig.add_subplot(gs[1, 2])
ax.hist(residuals, bins=50, color="#8c564b", edgecolor="white",
        density=True, alpha=0.8)
res_mu, res_sigma = residuals.mean(), residuals.std()
xr = np.linspace(residuals.min(), residuals.max(), 300)
ax.plot(xr, stats.norm.pdf(xr, res_mu, res_sigma), "r-", linewidth=2,
        label="Normal PDF")
ax.set_title("Residual Distribution")
ax.set_xlabel("Residual")
ax.set_ylabel("Density")
ax.legend()

# (e) Cook's Distance plot
ax = fig.add_subplot(gs[2, 0])
ax.stem(range(len(cooks_d)), cooks_d, markerfmt="C1o", linefmt="C1-",
        basefmt="C7-")
ax.axhline(threshold_cooks, color="red", linestyle="--",
           label=f"Threshold 4/n={threshold_cooks:.4f}")
ax.set_xlabel("Observation Index")
ax.set_ylabel("Cook's Distance")
ax.set_title("Cook's Distance (Influence Diagnostics)")
ax.legend()

# (f) Confusion Matrix
ax = fig.add_subplot(gs[2, 1])
cm = confusion_matrix(y_dir_test, y_dir_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=["Down", "Up"])
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Logistic Regression — Confusion Matrix")

# (g) ROC curve (manual)
from sklearn.metrics import roc_curve, auc as sk_auc
fpr, tpr, _ = roc_curve(y_dir_test, y_dir_pred_proba)
roc_auc = sk_auc(fpr, tpr)
ax = fig.add_subplot(gs[2, 2])
ax.plot(fpr, tpr, color="#d62728", lw=2,
        label=f"ROC (AUC = {roc_auc:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — Logistic Regression")
ax.legend()

plt.savefig("phase3_modelling.png", dpi=150, bbox_inches="tight")
plt.show()
print("  ✔ Figure saved: phase3_modelling.png")

# ============================================================================
#  FINAL SUMMARY
# ============================================================================
banner("PROJECT SUMMARY", "═")
print(f"""
  Stock Analyzed      : {STOCK_NAME}
  Dataset Size        : {len(df)} trading days

  ── Phase 1 ─────────────────────────────────────────────────────────
  Daily Return  → Mean: {df['Daily_Return'].mean():.4f}%,
                  Std:  {df['Daily_Return'].std():.4f}%
  Volume        → Mean: {df['Volume'].mean():,.0f},
                  Std:  {df['Volume'].std():,.0f}
  Hypothesis Test: p = {p_val:.4f}
    → Volume {"IS" if p_val < 0.05 else "is NOT"} significantly different on up vs down days.

  ── Phase 2 ─────────────────────────────────────────────────────────
  PC1 explains {explained_var[0]:.2f}% of variance in [Open, High, Low, Volume].
  {n_components_95} PC(s) required to explain ≥ 95% of total variance.
  Dimensionality can be reduced from 4 → {n_components_95} feature(s) with minimal info loss.

  ── Phase 3 ─────────────────────────────────────────────────────────
  Multiple Linear Regression:
    R²   = {r2:.6f}
    RMSE = {rmse:.4f}
    MAE  = {mae:.4f}
  Logistic Regression:
    AUC  = {roc_auc:.4f}
  Influential observations (Cook's D > 4/n): {n_influential}
    (These likely correspond to market crash / spike events.)

  Output figures:
    • phase1_eda.png
    • phase2_pca.png
    • phase3_modelling.png
""")
