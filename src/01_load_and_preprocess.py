import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def load_bpad200(data_dir="data"):
    """Load the full 525-feature BPAD200 dataset and separate X, y, and metadata."""
    filepath = os.path.join(data_dir, "BPAD200.csv")
    df = pd.read_csv(filepath)

    protein_ids = df["Id"]
    # Convert labels from {-1, 1} to {0, 1} for standard scikit-learn compatibility
    y = (df["Label"] == 1).astype(int)
    X = df.drop(columns=["Id", "Label"])

    return X, y, protein_ids


def load_bpad200_species(data_dir="data"):
    """Load BPAD200 with bacterial species annotations for LOBOV validation."""
    filepath = os.path.join(data_dir, "BPAD200_Species.csv")
    df = pd.read_csv(filepath)

    protein_ids = df["Id"]
    species = df["Species"]
    y = (df["Label"] == 1).astype(int)
    X = df.drop(columns=["Id", "Species", "Label"])

    return X, y, species, protein_ids


def load_bpad200_top10(data_dir="data"):
    """Load the pre-selected Top 10 features dataset."""
    filepath = os.path.join(data_dir, "BPAD200_Top10.csv")
    df = pd.read_csv(filepath)

    protein_ids = df["Id"]
    y = (df["Label"] == 1).astype(int)
    X = df.drop(columns=["Id", "Label"])

    return X, y, protein_ids


def scale_to_unit_range(X_train, X_test=None):
    """
    Scale features to [-1, 1] as described in Section 3.2 of Heinson et al. (2019).
    Fits the scaler strictly on training folds to prevent data leakage.
    """
    scaler = MinMaxScaler(feature_range=(-1, 1))
    X_train_scaled = scaler.fit_transform(X_train)

    if X_test is not None:
        X_test_scaled = scaler.transform(X_test)
        return X_train_scaled, X_test_scaled

    return X_train_scaled


if __name__ == "__main__":
    X, y, ids = load_bpad200()
    _, _, species, _ = load_bpad200_species()
    X_top10, _, _ = load_bpad200_top10()

    print(f"Full dataset shape: {X.shape} (200 BPAs, 200 non-BPAs)")
    print(f"Top-10 dataset shape: {X_top10.shape}")
    print(f"Feature range: [{X.min().min():.2f}, {X.max().max():.2f}]")
    print(f"Total bacterial species: {species.nunique()}")
    print(f"Species with > 4 examples (LOBOV eligible): {(species.value_counts() > 4).sum()}")
