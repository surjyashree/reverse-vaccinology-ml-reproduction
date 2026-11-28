import os
import importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, ExtraTreesClassifier

# Import helper functions from 01_load_and_preprocess.py
spec = importlib.util.spec_from_file_location(
    "preprocess", os.path.join("src", "01_load_and_preprocess.py")
)
preprocess = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preprocess)


def analyze_feature_weights(X_top10, y, output_path="results/ext_feature_importance.png"):
    """Fit Logistic Regression on [-1, 1] scaled Top 10 features and plot weights."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    X_scaled = preprocess.scale_to_unit_range(X_top10)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_scaled, y)

    coef_df = pd.DataFrame({
        "Feature": X_top10.columns,
        "Coefficient": clf.coef_[0],
        "Abs_Weight": np.abs(clf.coef_[0]),
    }).sort_values("Abs_Weight", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#2E7D32" if c > 0 else "#C62828" for c in coef_df["Coefficient"]]
    ax.barh(coef_df["Feature"], coef_df["Coefficient"], color=colors, edgecolor="black")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Logistic Regression Coefficient ([-1, 1] Scaled Features)")
    ax.set_title("Extension: Top 10 Feature Importance for BPA Prediction")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)

    return coef_df.sort_values("Abs_Weight", ascending=False)


def compare_extensions_ltocv_lobov(X_top10, y, species, random_state=42):
    """Compare L1/L2 Logistic Regression, Gradient Boosting, and Extra Trees on LTOCV and LOBOV."""
    models = {
        "Logistic Regression (Paper Baseline, C=1.0)": LogisticRegression(C=1.0, max_iter=1000, random_state=random_state),
        "Logistic Regression (L2 Tuned, C=0.1)": LogisticRegression(C=0.1, max_iter=1000, random_state=random_state),
        "Logistic Regression (L1 Sparse, C=0.5)": LogisticRegression(penalty="l1", solver="liblinear", C=0.5, random_state=random_state),
        "Gradient Boosting (100 trees, depth=2)": GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=random_state),
        "Extra Trees (300 trees)": ExtraTreesClassifier(n_estimators=300, random_state=random_state),
    }

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=random_state)
    sp_counts = species.value_counts()
    eligible_species = sp_counts[sp_counts > 4].index.tolist()

    summary = []
    for name, clf in models.items():
        ltocv_aucs = []
        for tr, te in cv.split(X_top10, y):
            X_tr, X_te = preprocess.scale_to_unit_range(X_top10.iloc[tr], X_top10.iloc[te])
            clf.fit(X_tr, y.iloc[tr])
            ltocv_aucs.append(roc_auc_score(y.iloc[te], clf.predict_proba(X_te)[:, 1]))

        lobov_aucs = []
        for sp in eligible_species:
            mask = species == sp
            if y[mask].nunique() < 2:
                continue
            X_tr, X_te = preprocess.scale_to_unit_range(X_top10.loc[~mask], X_top10.loc[mask])
            clf.fit(X_tr, y[~mask])
            lobov_aucs.append(roc_auc_score(y[mask], clf.predict_proba(X_te)[:, 1]))

        summary.append({
            "Model": name,
            "LTOCV_Mean_AUC": round(float(np.mean(ltocv_aucs)), 3),
            "LTOCV_SD": round(float(np.std(ltocv_aucs)), 3),
            "LOBOV_Mean_AUC": round(float(np.mean(lobov_aucs)), 3),
            "LOBOV_SD": round(float(np.std(lobov_aucs)), 3),
        })

    return pd.DataFrame(summary)


if __name__ == "__main__":
    X_top10, y, _ = preprocess.load_bpad200_top10()
    _, _, species, _ = preprocess.load_bpad200_species()

    coef_df = analyze_feature_weights(X_top10, y)
    print("\n=== Top 10 Feature Coefficients ===")
    print(coef_df[["Feature", "Coefficient"]].to_string(index=False))

    ext_df = compare_extensions_ltocv_lobov(X_top10, y, species)
    print("\n=== Extension Benchmark: LTOCV vs. LOBOV ===")
    print(ext_df.to_string(index=False))
