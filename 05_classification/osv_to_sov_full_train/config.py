"""
Shared configuration for the OSV -> SOV full-training experiment.

Everything here mirrors the conventions used by the strict held-out pipeline in
`Qualitative Analysis/Non-Canonical Order Classification/` so that the two sets
of numbers are directly comparable.  The only thing that changes between the two
is *which rows are allowed into the training set* (see CONDITIONS below).
"""

import os

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# ─────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))

# The existing strict-eval folder holds the Joachims feature matrices and the
# cached word-order annotations.  We read from it, we never write to it.
SOURCE_DIR = os.path.abspath(os.path.join(HERE, os.pardir,
                                          "Non-Canonical Order Classification"))

FEATURE_CSVS = {
    "GPT":   os.path.join(SOURCE_DIR, "GPT_joachims_transformed.csv"),
    "MuRIL": os.path.join(SOURCE_DIR, "Muril_joachims_transformed.csv"),
}

# Cache of detected word orders, produced by the strict-eval notebooks
# (SSF -> CoNLL-U -> LCS variant projection -> detect_word_order).
# It is model independent: both notebooks derive it from the same HDTB trees and
# the same variant texts, so the same file annotates both feature matrices.
WORD_ORDER_JSON = os.path.join(SOURCE_DIR, "word_orders.json")

# Sentence text, used only to attach readable Hindi to the prediction dumps.
SURPRISAL_CSV = os.path.join(SOURCE_DIR, "Muril_surprisal_analysis.csv")

OUT_DIR = os.path.join(HERE, "outputs")
PRED_DIR = os.path.join(OUT_DIR, "predictions")

# ─────────────────────────────────────────────────────────────
# Evaluation subset
# ─────────────────────────────────────────────────────────────
# Strict definition, as used in the paper: the reference is a *full*
# object-fronted OSV sentence and the variant is a *full* canonical SOV
# sentence.  Applied identically to both language models.
TEST_REF_ORDER = "OSV"
TEST_VAR_ORDER = "SOV"

# ─────────────────────────────────────────────────────────────
# Training conditions
# ─────────────────────────────────────────────────────────────
# strict_holdout  – the published protocol.  Every reference group that
#                   contributes an OSV->SOV pair is removed from training, so
#                   the classifier has never seen those sentences in any form.
# all_train       – Nothing is held out: the full
#                   Joachims matrix, including the OSV->SOV rows themselves, is
#                   used for training, then the same rows are scored.
# group_included  – middle ground: the OSV->SOV reference groups stay in
#                   training, but the exact evaluated rows are removed.  This
#                   separates "never saw the sentence" from "never saw this
#                   exact pair".
CONDITIONS = ["strict_holdout", "all_train", "group_included"]

# ─────────────────────────────────────────────────────────────
# Feature subsets (identical to the published grid, 9 features total)
# Peak_ZScore is deliberately excluded, per the paper's feature definition.
# ─────────────────────────────────────────────────────────────
FEATURE_EXPERIMENTS = {
    "1. Peak Difficulty":      ["Max Surprisal (Max)", "Max_2", "Max_3", "Max_Norm_Score"],
    "2. Global Load":          ["Total Surprisal (Sum)", "Mean Surprisal", "Mean_Q1"],
    "3. Variance":             ["Std Dev", "Max_Adj_Sum", "Max_Norm_Score"],
    "4. Orthogonal Champions": ["Max Surprisal (Max)", "Mean Surprisal", "Max_Norm_Score"],
    "5. Baseline (All)":       [
        "Total Surprisal (Sum)", "Max Surprisal (Max)", "Std Dev",
        "Mean Surprisal", "Mean_Q1", "Max_2", "Max_3",
        "Max_Adj_Sum", "Max_Norm_Score",
    ],
}

RANDOM_STATE = 42


def build_models():
    """Fresh, unfitted instances of the seven published classifiers."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000),
        ),
        "Ridge Classifier": make_pipeline(
            StandardScaler(),
            RidgeClassifier(),
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=15,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            random_state=RANDOM_STATE,
        ),
        "GaussianNB": make_pipeline(
            StandardScaler(),
            GaussianNB(),
        ),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                alpha=0.0001,
                batch_size=1024,
                learning_rate_init=0.001,
                max_iter=500,
                early_stopping=True,
                random_state=RANDOM_STATE,
            ),
        ),
    }


MODEL_NAMES = list(build_models().keys())
