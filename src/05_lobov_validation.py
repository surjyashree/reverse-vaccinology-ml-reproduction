import os
import importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Import helper functions from 01_load_and_preprocess.py
spec = importlib.util.spec_from_file_location(
    "preprocess", os.path.join("src", "01_load_and_preprocess.py")
)
preprocess = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preprocess)


# Exact species order shown along the x-axis of Figure 6 in Heinson et al. (2019)
FIG6_SPECIES_ORDER = [
    "Bacillus anthracis",
    "Borrelia burgdorferi",
    "Campylobacter jejuni",
    "Haemophilus influenzae",
    "Helicobacter pylori",
    "Pseudomonas aeruginosa",
    "Staphylococcus aureus",
    "Streptococcus agalactiae",
    "Streptococcus pneumoniae",
    "Streptococcus pyogenes",
    "Streptococcus suis",
    "Treponema pallidum",
    "Escherichia coli",
    "Bordetella pertussis",
    "Brucella abortus",
    "Brucella melitensis",
    "Chlamydia trachomatis",
    "Chlamydophila pneumoniae",
    "Legionella pneumophila",
    "Leptospira interrogans",
    "Mycobacterium bovis",
    "Mycobacterium tuberculosis",
    "Neisseria meningitidis",
    "Salmonella enterica",
    "Yersinia pestis",
]


def run_lobov(X, y, species, top10_cols, min_examples=5, random_state=42):
    """
    Perform Leave-One-Bacteria-Out Validation (LOBOV) across all bacterial
    species with > 4 examples (Section 2.4 & Fig 6).
    """
    sp_counts = species.value_counts()
    eligible_species = sp_counts[sp_counts >= min_examples].index.tolist()

    records = []
    for sp in eligible_species:
        test_mask = species == sp
        y_test = y[test_mask]

        # ROC AUC requires at least one positive (BPA) and one negative (non-BPA)
        if y_test.nunique() < 2:
            continue

        X_train = X.loc[~test_mask, top10_cols]
        y_train = y[~test_mask]
        X_test = X.loc[test_mask, top10_cols]

        X_tr_scaled, X_te_scaled = preprocess.scale_to_unit_range(X_train, X_test)

        clf = LogisticRegression(max_iter=1000, random_state=random_state)
        clf.fit(X_tr_scaled, y_train)
        probs = clf.predict_proba(X_te_scaled)[:, 1]

        records.append({
            "Species": sp,
            "Total_Proteins": int(test_mask.sum()),
            "BPAs": int(y_test.sum()),
            "Non_BPAs": int((1 - y_test).sum()),
            "AUC": float(roc_auc_score(y_test, probs)),
        })

    return pd.DataFrame(records)


def plot_fig6_lobov(lobov_df, output_path="results/fig6_lobov_species_auc.png"):
    """Reproduce Figure 6: Bar chart of per-species LOBOV AUC scores."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Order species to match Figure 6 in the paper
    ordered_df = (
        lobov_df.set_index("Species")
        .reindex(FIG6_SPECIES_ORDER)
        .dropna(subset=["AUC"])
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(
        ordered_df["Species"],
        ordered_df["AUC"],
        color="#8E8E8E",
        edgecolor="black",
        linewidth=0.8,
    )

    ax.set_ylabel("Area Under the Curve (AUC)")
    ax.set_xlabel("Left-Out Bacterial Species")
    ax.set_title("Reproduction of Fig 6: Leave-One-Bacteria-Out Validation (LOBOV)")
    ax.set_ylim(0.0, 1.05)
    plt.xticks(rotation=90, fontstyle="italic")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    X_full, y, species, _ = preprocess.load_bpad200_species()
    X_top10, _, _ = preprocess.load_bpad200_top10()
    top10_cols = list(X_top10.columns)

    lobov_df = run_lobov(X_full, y, species, top10_cols)
    os.makedirs("results", exist_ok=True)
    lobov_df.sort_values("AUC", ascending=False).to_csv(
        "results/lobov_species_metrics.csv", index=False
    )

    print("\n--- Figure 6 LOBOV Results (n = 25 Species) ---")
    print(lobov_df.sort_values("AUC", ascending=False).to_string(index=False))
    print(f"\nMean LOBOV AUC across 25 species: {lobov_df['AUC'].mean():.3f} ± {lobov_df['AUC'].std():.3f}")

    plot_fig6_lobov(lobov_df)
