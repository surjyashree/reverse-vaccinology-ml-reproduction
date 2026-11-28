import os
import importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFE

# Import helper functions from 01_load_and_preprocess.py
spec = importlib.util.spec_from_file_location(
    "preprocess", os.path.join("src", "01_load_and_preprocess.py")
)
preprocess = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preprocess)


def evaluate_lr_ltocv(X, y, n_splits=10, random_state=42):
    """Return per-fold LTOCV AUCs and mean accuracy for Logistic Regression."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    aucs, accs = [], []

    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = preprocess.scale_to_unit_range(
            X.iloc[train_idx], X.iloc[test_idx]
        )
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        clf = LogisticRegression(max_iter=1000, random_state=random_state)
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_test)[:, 1]
        preds = clf.predict(X_test)

        aucs.append(roc_auc_score(y_test, probs))
        accs.append(accuracy_score(y_test, preds))

    return np.array(aucs), float(np.mean(accs))


def trace_backward_elimination(X, y, step=5, random_state=42):
    """
    Trace LTOCV accuracy and AUC as features are eliminated backward
    from 525 down to 10 (reproducing the curve shape in Figure 4).
    """
    X_scaled = pd.DataFrame(preprocess.scale_to_unit_range(X), columns=X.columns)
    base_lr = LogisticRegression(max_iter=1000, random_state=random_state)

    # Fit RFE to rank all 525 features from most informative (rank 1) to least
    selector = RFE(estimator=base_lr, n_features_to_select=10, step=1)
    selector.fit(X_scaled, y)
    ranking = selector.ranking_

    top10_features = list(X.columns[ranking == 1])

    feature_counts = list(range(X.shape[1], 9, -step))
    if 10 not in feature_counts:
        feature_counts.append(10)

    curve_records = []
    for k in feature_counts:
        # Keep the top k ranked features (lowest rank numbers)
        selected_cols = X.columns[np.argsort(ranking)[:k]]
        aucs, mean_acc = evaluate_lr_ltocv(X[selected_cols], y, random_state=random_state)
        curve_records.append({
            "num_features": k,
            "mean_auc": float(np.mean(aucs)),
            "mean_accuracy_pct": mean_acc * 100.0,
        })

    return pd.DataFrame(curve_records), top10_features


def plot_fig3_and_fig4(aucs_all, aucs_top10_paper, aucs_top10_gbfe, curve_df):
    """Save Figure 3 (preprocessing/selection boxplots) and Figure 4 (GBFE curve)."""
    os.makedirs("results", exist_ok=True)

    # Figure 3: Boxplot comparing All 525 Features vs Paper Top 10 vs GBFE Top 10
    fig, ax = plt.subplots(figsize=(8, 5))
    data = [aucs_all, aucs_top10_paper, aucs_top10_gbfe]
    labels = [
        "All 525 Features\n(Scaled [-1, 1])",
        "Paper Top 10\n(BPAD200_Top10)",
        "GBFE Top 10\n(Selected)",
    ]
    bp = ax.
