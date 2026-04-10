import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from pathlib import Path
from factor_analyzer import FactorAnalyzer, calculate_kmo, calculate_bartlett_sphericity
from semopy import Model, calc_stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb


# Configuration
LIKERT_MIN = 1
LIKERT_MAX = 7

CONSTRUCTS = {
    "Software": [f"S{i}" for i in range(1, 7)],
    "Hardware": [f"H{i}" for i in range(1, 7)],
    "Environment": [f"E{i}" for i in range(1, 7)],
    "Liveware_Organization": [f"LO{i}" for i in range(1, 7)],
    "Liveware_Customer": [f"LC{i}" for i in range(1, 7)],
    "Startup_Failure": [f"SF{i}" for i in range(1, 7)],
}

DISPLAY_NAMES = {
    "Software": "Software",
    "Hardware": "Hardware",
    "Environment": "Environment",
    "Liveware_Organization": "Liveware Organization",
    "Liveware_Customer": "Liveware Customer",
    "Startup_Failure": "Startup Failure",
}

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def cronbach_alpha(df_items):
    items = df_items.to_numpy().T
    item_var = items.var(axis=1, ddof=1)
    total_var = items.sum(axis=0).var(ddof=1)
    n = items.shape[0]
    return (n / (n - 1)) * (1 - item_var.sum() / total_var)


def compute_srmr(model, df):
    observed = list(model.vars["observed"])
    sample_cov = df[observed].cov().to_numpy()
    implied_cov = model.calc_sigma()[0]

    sd1 = np.sqrt(np.diag(sample_cov))
    sd2 = np.sqrt(np.diag(implied_cov))

    corr1 = sample_cov / np.outer(sd1, sd1)
    corr2 = implied_cov / np.outer(sd2, sd2)

    residual = corr1 - corr2
    lower = np.tril_indices_from(residual)

    return np.sqrt(np.mean(residual[lower] ** 2))


def save_fit(model, df, filename):
    stats = calc_stats(model)
    stats["SRMR"] = compute_srmr(model, df)
    stats.to_csv(filename)


# Load dataset
df = pd.read_excel("Data for Startup Failure.xlsx")

item_cols = sum(CONSTRUCTS.values(), [])
data = df[item_cols].copy()


# Descriptive statistics
data.describe().to_csv(OUTPUT_DIR / "descriptives.csv")


# Correlation analysis
corr = data.corr()
plt.figure(figsize=(12, 10))
sns.heatmap(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.savefig(OUTPUT_DIR / "heatmap.png")
plt.close()


# KMO and Bartlett test
kmo_all, kmo_model = calculate_kmo(data)
bartlett_chi2, bartlett_p = calculate_bartlett_sphericity(data)

pd.DataFrame({
    "Metric": ["KMO", "Bartlett_ChiSquare", "Bartlett_p"],
    "Value": [kmo_model, bartlett_chi2, bartlett_p]
}).to_csv(OUTPUT_DIR / "kmo_bartlett.csv", index=False)


# Exploratory Factor Analysis
fa = FactorAnalyzer(rotation=None)
fa.fit(data)
eigenvalues, variance = fa.get_eigenvalues()

efa = FactorAnalyzer(n_factors=6, rotation="varimax")
efa.fit(data)

pd.DataFrame(
    efa.loadings_,
    index=item_cols
).to_csv(OUTPUT_DIR / "efa_loadings.csv")


# Reliability
alpha_results = []
for c, items in CONSTRUCTS.items():
    alpha_results.append([DISPLAY_NAMES[c], cronbach_alpha(df[items])])

pd.DataFrame(alpha_results, columns=["Construct", "Alpha"]).to_csv(
    OUTPUT_DIR / "reliability.csv", index=False
)


# Composite scores
for c, items in CONSTRUCTS.items():
    df[f"{c}_mean"] = df[items].mean(axis=1)


# PCA
features = [f"{c}_mean" for c in CONSTRUCTS]
X_scaled = StandardScaler().fit_transform(df[features])

pca = PCA(n_components=2)
scores = pca.fit_transform(X_scaled)

pd.DataFrame(scores, columns=["PC1", "PC2"]).to_csv(
    OUTPUT_DIR / "pca_scores.csv", index=False
)


# CFA Model
model_desc = """
Software =~ S1 + S2 + S3 + S4 + S5 + S6
Hardware =~ H1 + H2 + H3 + H4 + H5 + H6
Environment =~ E1 + E2 + E3 + E4 + E5 + E6
Liveware_Organization =~ LO1 + LO2 + LO3 + LO4 + LO5 + LO6
Liveware_Customer =~ LC1 + LC2 + LC3 + LC4 + LC5 + LC6
Startup_Failure =~ SF1 + SF2 + SF3 + SF4 + SF5 + SF6
"""

cfa = Model(model_desc)
cfa.fit(data)
cfa.inspect(std_est=True).to_csv(OUTPUT_DIR / "cfa_results.csv")

save_fit(cfa, data, OUTPUT_DIR / "cfa_fit.csv")


# SEM Model
sem_desc = model_desc + """
Startup_Failure ~ Software + Hardware + Environment + Liveware_Organization + Liveware_Customer
"""

sem = Model(sem_desc)
sem.fit(data)

sem.inspect(std_est=True).to_csv(OUTPUT_DIR / "sem_results.csv")
save_fit(sem, data, OUTPUT_DIR / "sem_fit.csv")


# Machine Learning models
X = df[[f"{c}_mean" for c in CONSTRUCTS if c != "Startup_Failure"]]
y = df["Startup_Failure_mean"]

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

rf = RandomForestRegressor(random_state=42)
rf.fit(X_train, y_train)

xgb_model = xgb.XGBRegressor(random_state=42)
xgb_model.fit(X_train, y_train)

results = pd.DataFrame({
    "Model": ["Random Forest", "XGBoost"],
    "R2": [
        r2_score(y_test, rf.predict(X_test)),
        r2_score(y_test, xgb_model.predict(X_test))
    ]
})

results.to_csv(OUTPUT_DIR / "ml_results.csv", index=False)

print("All analysis completed successfully.")