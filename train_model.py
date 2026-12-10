import json
import os
import re
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
    classification_report,
)
from xgboost import XGBClassifier

# Always work from the folder that contains this script.
os.chdir(Path(__file__).resolve().parent)

# ======================================
# SETTINGS
# ======================================
CV_FOLDS = 5          # k in k-fold cross-validation
RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "heart_disease"
MAX_PR_POINTS = 120   # precision-recall curves are down-sampled for the app

# ======================================
# PATHS
# ======================================
MODELS_DIR = Path("models")
ALL_MODELS_DIR = MODELS_DIR / "all_models"
MODELS_DIR.mkdir(exist_ok=True)
ALL_MODELS_DIR.mkdir(exist_ok=True)

# ======================================
# LOAD DATASET
# ======================================
df = pd.read_csv("dataset/heart.csv", encoding="latin1")

df = df.drop(
    [
        "full_name", "country", "state", "gender", "first_name",
        "last_name", "hospital", "treatment", "treatment_date",
    ],
    axis=1,
    errors="ignore",
)

X = df.drop(TARGET, axis=1)
y = df[TARGET]

print("Model input features:", X.columns.tolist())

# ======================================
# SPLIT + SCALE (same settings the app verifies against)
# ======================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
joblib.dump(scaler, MODELS_DIR / "scaler.pkl")

# ======================================
# DATA QUALITY + LEAKAGE CHECKS
# ======================================
# A test row whose five input values are identical to a training row can
# inflate test accuracy, because the model has effectively seen it before.
feature_cols = X.columns.tolist()
full = pd.concat([X, y], axis=1)

train_keys = {tuple(r) for r in X_train.to_numpy().tolist()}
test_in_train = np.array(
    [tuple(r) in train_keys for r in X_test.to_numpy().tolist()], dtype=bool
)
unseen_mask = ~test_in_train

label_conflicts = int(
    (full.groupby(feature_cols)[TARGET].nunique() > 1).sum()
)

data_checks = {
    "n_records": int(len(df)),
    "duplicate_input_rows": int(X.duplicated().sum()),
    "duplicate_full_rows": int(full.duplicated().sum()),
    "label_conflict_groups": label_conflicts,
    "test_rows_identical_to_train": int(test_in_train.sum()),
    "test_rows_identical_to_train_pct": float(test_in_train.mean()),
    "test_rows_unseen": int(unseen_mask.sum()),
    "class_counts": {
        "all": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "train": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
        "test": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
    },
    "test_positive_rate": float(y_test.mean()),
}

print("\n===== DATA CHECKS =====")
print(f"Records                          : {data_checks['n_records']}")
print(f"Duplicate input rows             : {data_checks['duplicate_input_rows']}")
print(f"Same inputs, different outcome   : {label_conflicts} groups")
print(
    f"Test rows identical to a train row: "
    f"{data_checks['test_rows_identical_to_train']} "
    f"({data_checks['test_rows_identical_to_train_pct'] * 100:.2f}%)"
)

# ======================================
# ALL 9 ALGORITHMS
# ======================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "KNN": KNeighborsClassifier(),
    # SVC(probability=True) is deprecated; calibration gives probabilities.
    "SVM": CalibratedClassifierCV(SVC(random_state=42), ensemble=False),
    "Naive Bayes": GaussianNB(),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
}

cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

results = []
fitted = {}


def downsample_curve(precision, recall, max_points=MAX_PR_POINTS):
    """Keep at most `max_points` points of a precision-recall curve."""
    n = len(precision)
    if n <= max_points:
        idx = np.arange(n)
    else:
        idx = np.unique(np.linspace(0, n - 1, max_points).astype(int))
    return {
        "precision": [round(float(precision[i]), 5) for i in idx],
        "recall": [round(float(recall[i]), 5) for i in idx],
    }


for name, mdl in models.items():
    print(f"\n===== Training: {name} =====")
    mdl.fit(X_train_s, y_train)
    pred = mdl.predict(X_test_s)

    proba = None
    try:
        proba = mdl.predict_proba(X_test_s)[:, 1]
        auc = float(roc_auc_score(y_test, proba))
    except Exception:
        auc = None

    # k-fold cross-validation on the TRAINING split only. The scaler is
    # re-fitted inside every fold (pipeline), so no fold sees its own
    # validation data during scaling.
    cv_scores = cross_val_score(
        make_pipeline(StandardScaler(), clone(mdl)),
        X_train, y_train, cv=cv, scoring="accuracy",
    )

    # Precision-recall curve on the held-out test split.
    ap = None
    pr = None
    if proba is not None:
        prec, rec, _ = precision_recall_curve(y_test, proba)
        ap = float(average_precision_score(y_test, proba))
        pr = downsample_curve(prec, rec)

    # Accuracy on test rows whose inputs never appear in the training split.
    y_test_arr = y_test.to_numpy()
    acc_unseen = (
        float(accuracy_score(y_test_arr[unseen_mask], pred[unseen_mask]))
        if unseen_mask.any() else None
    )

    row = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "auc": auc,
        "ap": ap,
        "cv_scores": [float(s) for s in cv_scores],
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
        "accuracy_unseen_inputs": acc_unseen,
        "pr": pr,
        "file": re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") + ".pkl",
    }
    results.append(row)
    fitted[name] = mdl

    joblib.dump(mdl, ALL_MODELS_DIR / row["file"])
    print(
        f"{CV_FOLDS}-fold CV accuracy: {row['cv_mean']:.4f} "
        f"(+/- {row['cv_std']:.4f})   Test accuracy: {row['accuracy']:.4f}"
    )
    print(classification_report(y_test, pred))

# ======================================
# PICK THE BEST
# Ranked by mean cross-validated accuracy. Test accuracy, then F1, then AUC
# only break ties, so the test split is not what chooses the winner.
# ======================================
best = max(
    results,
    key=lambda r: (
        r["cv_mean"], r["accuracy"], r["f1"],
        r["auc"] if r["auc"] is not None else 0,
    ),
)

joblib.dump(fitted[best["model"]], MODELS_DIR / "best_model.pkl")

with open(MODELS_DIR / "model_comparison.json", "w") as f:
    json.dump(
        {
            "best_model": best["model"],
            "selection_metric": "cv_accuracy",
            "cv_folds": CV_FOLDS,
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "sklearn_version": sklearn.__version__,
            "data_checks": data_checks,
            "results": results,
        },
        f,
        indent=2,
    )

# ======================================
# SUMMARY
# ======================================
summary = (
    pd.DataFrame(results)[
        ["model", "cv_mean", "cv_std", "accuracy", "precision",
         "recall", "f1", "auc", "ap", "accuracy_unseen_inputs"]
    ]
    .sort_values("cv_mean", ascending=False)
)
print("\n===== FINAL COMPARISON (ranked by CV accuracy) =====")
print(summary.to_string(index=False))
print(
    f"\nBest model: {best['model']}  "
    f"(CV accuracy {best['cv_mean']:.4f}, test accuracy {best['accuracy']:.4f})"
)
print("Saved: models/best_model.pkl, models/scaler.pkl, "
      "models/model_comparison.json, models/all_models/*.pkl")