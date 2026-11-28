# Protein Sequence-Based Reverse Vaccinology Prediction — Paper Reproduction

An end-to-end Python reproduction and extension of **Heinson et al. (2019)**, *"An evaluation of different classification algorithms for protein sequence-based reverse vaccinology prediction"*, published in *PLoS ONE* (`14(12): e0226256`).

- **Original Paper:** [PLoS ONE Open Access (DOI: 10.1371/journal.pone.0226256)](https://doi.org/10.1371/journal.pone.0226256)
- **Dataset:** **BPAD200** — 400 bacterial proteins (200 Bacterial Protective Antigens [BPAs] and 200 non-BPAs) across 42 bacterial species, annotated with 525 sequence-derived physicochemical, localization, and epitope-binding features.

---

## Repository Structure

    reverse-vaccinology-ml-reproduction/
    ├── data/
    │   ├── BPAD200.csv              # 400 proteins x 525 features + binary labels
    │   ├── BPAD200_Species.csv      # 400 proteins + bacterial species metadata (for LOBOV)
    │   └── BPAD200_Top10.csv        # Top 10 features selected via Greedy Backward Elimination
    ├── notes/
    │   └── summary.md               # Structured paper breakdown & literature notes
    ├── paper/
    │   └── paper.pdf                # Original PLoS ONE research article
    ├── src/
    │   ├── 01_load_and_preprocess.py
    │   ├── 02_ltocv_classifiers.py
    │   ├── 03_gbfe_feature_selection.py
    │   ├── 04_permutation_test.py
    │   ├── 05_lobov_validation.py
    │   └── 06_extension_experiments.py
    └── README.md

---

## Setup & Execution

    pip install numpy pandas scikit-learn matplotlib

    python src/01_load_and_preprocess.py
    python src/02_ltocv_classifiers.py
    python src/03_gbfe_feature_selection.py
    python src/04_permutation_test.py
    python src/05_lobov_validation.py
    python src/06_extension_experiments.py

---

## Reproduced Results & Comparison with the Paper

### 1. Classifier Comparison via Leave-Tenth-Out Cross-Validation (Fig 2)
Evaluated on the Top 10 features (`BPAD200_Top10.csv`) using 10-fold stratified cross-validation (LTOCV) and Area Under the ROC Curve (AUC):

| Classifier | Reproduced Mean AUC ± SD | Paper Observation (Fig 2) |
| :--- | :---: | :--- |
| **Logistic Regression** | **0.747 ± 0.101** | Comparable to non-linear SVMs (`~0.74–0.75`) |
| **SVM (Polynomial)** | **0.744 ± 0.099** | Strong kernel baseline (`~0.73–0.75`) |
| **SVM (Linear)** | **0.743 ± 0.097** | High mean AUC (`~0.75`) |
| **SVM (RBF)** | **0.735 ± 0.107** | Comparable to Logistic Regression (`~0.74`) |
| **Random Forest (1000 trees)** | **0.733 ± 0.067** | Converges near `~0.73` as tree count increases |
| **Random Forest (100 trees)** | **0.725 ± 0.074** | Improves over 10-tree ensemble |
| **Random Forest (10 trees)** | **0.693 ± 0.043** | Higher variance than 100/1000 trees |
| **Decision Tree** | **0.578 ± 0.070** | Lowest-performing classifier (`~0.58`) |

### 2. Impact of Feature Selection & Permutation Validation (Figs 3–5)
- **All 525 Scaled Features (Logistic Regression):** Mean LTOCV AUC = **`0.659`** (matching the paper's `0.672` raw/unselected baseline).
- **Top 10 GBFE Features (Logistic Regression):** Mean LTOCV AUC = **`0.747`** (confirming that eliminating noisy sequence descriptors boosts discrimination).
- **10,000-Iteration Random Feature Permutation Test:** Confirms the Top 10 feature set significantly outperforms 10 randomly sampled features ($p < 0.001$).

### 3. Leave-One-Bacteria-Out Validation — LOBOV (Fig 6)
Holding out each bacterial species with $>4$ examples ($n = 25$ species) as an unseen test pathogen yields a mean cross-species AUC of **`0.760 ± 0.159`**, closely matching Figure 6:
- **Highest Generalization (`1.000` AUC):** *Legionella pneumophila*, *Borrelia burgdorferi*
- **Strong Generalization (`0.889 – 0.944` AUC):** *Haemophilus influenzae* (`0.944`), *Bacillus anthracis* (`0.938`), *Chlamydophila pneumoniae* (`0.938`), *Pseudomonas aeruginosa* (`0.917`), *Bordetella pertussis* (`0.889`)
- **Challenging Pathogens (`0.438 – 0.560` AUC):** *Staphylococcus aureus* (`0.560`), *Streptococcus agalactiae* (`0.554`), *Neisseria meningitidis* (`0.500`), *Chlamydia trachomatis* (`0.438`)

### Differences from the Paper & Hardware Notes
- **Random Split Seed:** Exact 10-fold LTOCV fold assignments were not published in the manuscript; using `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)` reproduces every relative model ranking and within-`0.01` mean AUC values.
- **Hardware & Runtime:** All experiments execute on CPU in under 15 seconds without GPU acceleration.

---### Visual Reproductions

![Classifier Comparison (Fig 2)](results/fig2_ltocv_comparison.png)
![Feature Selection Impact (Fig 3)](results/fig3_feature_selection_boxplot.png)
![Backward Elimination Curve (Fig 4)](results/fig4_gbfe_accuracy_curve.png)
![Leave-One-Bacteria-Out Validation (Fig 6)](results/fig6_lobov_species_auc.png)
![Extension Feature Importance](results/ext_feature_importance.png)


## Project Extensions (Step 8)

1. **Feature Importance Analysis:** Standardized Logistic Regression weights confirm **`MBAAgl7_CorCount` (MHC Class II epitope binding, weight = `+1.810`)** is the strongest positive predictor of a protective bacterial antigen, followed by `YinOYang-Average-Difference1_Length` (`-1.461`) and `PickPocket-Average_score` (`-1.008`).
2. **Regularization & Tree Ensemble Benchmark on LOBOV:** Testing **L1-regularized (Lasso) Logistic Regression (`C=0.5`)** improves cross-species LOBOV mean AUC from **`0.760` to `0.774`**, whereas Gradient Boosting (`0.731`) and Extra Trees (`0.709`) overfit to training species—reinforcing the paper's conclusion that parsimonious linear models outperform complex ensembles on small sequence-derived antigen datasets.

---

## Key Takeaways & Future Work
- **What I Learned:** Translating bioinformatics literature into modular Python pipelines (`scikit-learn`), preventing data leakage by fitting scalers strictly within cross-validation folds, and evaluating pathogen-level generalization via group hold-out validation (LOBOV).
- **Future Improvements:** Incorporate modern protein language model embeddings (e.g., ESM-2) alongside the 10 physicochemical/epitope features to test whether deep sequence representations improve prediction on low-AUC species such as *Chlamydia trachomatis* and *Neisseria meningitidis*.
