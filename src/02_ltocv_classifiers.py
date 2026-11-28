import os
import importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Import helper functions from 01_load_and_preprocess.py
spec = importlib.util.spec_from_file_location(
    "preprocess", os.path.join("src", "01_load_and_preprocess.py")
)
preprocess = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preprocess)


def get_classifiers(random_state=42):
    """Return the 8 classifiers evaluated in Fig 2 of Heinson et al. (2019)."""
    return {
        "SVM Linear": SVC(kernel="linear", probability=True, random_state=random_state),
        "SVM RBF": SVC(kernel="rbf", probability=True, random_state=random_state),
        "SVM Polynomial": SVC(kernel="poly", probability=True, random_state=random_state),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Random Forest\n10 trees": RandomForestClassifier(n_estimators=10, random_state=random_state),
        "Random Forest\n100 trees": RandomForestClassifier(n_estimators=100, random_state=random_state),
        "Random Forest\n1000 trees": RandomForestClassifier(n_estimators=1000, random_state=random_state),
    }


def evaluate_ltocv(X, y, classifiers, n_splits=10, random_state=42):
    """
    Perform Leave-Tenth-Out Cross-Validation (10-fold Stratified CV)
    and return a dictionary of per-fold AUC scores for each classifier.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results = {name: [] for name in classifiers}

    for train_idx, test_idx in cv.split(X, y):
        X_train, X_test = preprocess.scale_to_unit_range(
            X.iloc[train_idx], X.iloc[test_idx]
        )
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        for name, clf in classifiers.items():
            clf.fit(X_train, y_train)
            y_probs = clf.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_probs)
            results[name].append(auc)

    return results


def plot_fig2_boxplots(results, output_path="results/fig2_ltocv_comparison.png"):
    """Reproduce the Figure 2 boxplot comparing LTOCV AUCs across classifiers."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    labels = list(results.keys())
    auc_lists = [results[k] for k in labels]
    means = [np.mean(scores) for scores in auc_lists]

    fig, ax = plt.subplots(figsize=(10, 6))
    bp = ax.boxplot(auc_lists, labels=labels, patch_artist=True)

    for patch in bp["boxes"]:
        patch.set_facecolor("#B0BEC5")
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(2)

    # Plot mean AUC as a square marker, matching Fig 2 in the paper
    ax.plot(range(1, len(labels) + 1), means, "ks", markersize=7, label="Mean AUC")

    ax.set_ylabel("Area
