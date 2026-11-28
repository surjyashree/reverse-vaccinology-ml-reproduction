import os
import importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

# Import helper functions from 01_load_and_preprocess.py
spec = importlib.util.spec_from_file_location(
    "preprocess", os.path.join("src", "01_load_and_preprocess.py")
)
preprocess = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preprocess)


def fast_lr_ltocv_auc(X_scaled_np, y_np, splits):
    """
    Compute mean LTOCV AUC on pre-scaled numpy arrays using precomputed CV splits
    so 10,000 random feature permutations execute quickly.
    """
    aucs = []
    for train_idx, test_idx in splits:
        clf = LogisticRegression(max_iter=500, solver="lbfgs")
        clf.fit(X_scaled_np[train_idx], y_np[train_idx])
        probs = clf.predict_proba(X_scaled_np[test_idx])[:, 1]
        aucs.append(roc_auc_score(y_np[test_idx], probs))
    return float(np.mean(aucs))


def run_permutation_test(X, y, n_permutations=10000, n_features=10, random_state=42):
    """
    Sample `n_features` random features `n_permutations` times and compute
    LTOCV mean AUC with Logistic Regression (Section 2.3 & Fig 5).
    """
    rng = np.random.default_rng(random_state)
    X_scaled_np = preprocess.scale_to_unit_range(X)
    y_np = y.to_numpy()

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=random_state)
    splits = list(cv.split(X_scaled_np, y_np))

    total_cols = X_scaled_np.shape[1]
    random_aucs = np.zeros(n_permutations)

    for i in range(n_permutations):
        cols = rng.choice(total_cols, size=n_features, replace=False)
        random_aucs[i] = fast_lr_ltocv_auc(X_scaled_np[:, cols], y_np, splits)
        if (i + 1) % 2000 == 0:
            print(f"Completed {i + 1}/{n_permutations} permutations...")

    return random_aucs, splits


def plot_fig5_permutation_density(
    random_aucs, top10_auc, output_path="results/fig5_permutation_density.png"
):
    """Reproduce Figure 5: Density plot of 10,000 random 10-feature LTOCV AUCs."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))

    # Histogram + smooth density estimate
    counts, bins, _ = ax.hist(
        random_aucs,
        bins=45,
        density=True,
        color="#E0E0E0",
        edgecolor="#9E9E9E",
        alpha=0.85,
        label="10,000 Random 10-Feature Subsets",
    )

    ax.axvline(
        x=top10_auc,
        color="black",
        linestyle="-",
        linewidth=2,
        label=f"GBFE Top 10 Features (AUC = {top10_auc:.3f})",
    )

    ax.set_xlabel("Area Under the Curve (AUC)")
    ax.set_ylabel("Density")
    ax.set_title("Reproduction of Fig 5: Random 10-Feature Permutation Test (n = 10,000)")
    ax.set_xlim(0.50, 0.82)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    X_full, y, _ = preprocess.load_bpad200()
    X_top10, _, _ = preprocess.load_bpad200_top10()

    print("Running 10,000 random 10-feature permutations...")
    random_aucs, splits = run_permutation_test(X_full, y, n_permutations=10000)

    X_top10_scaled = preprocess.scale_to_unit_range(X_top10)
    top10_
