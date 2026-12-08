import json
import re
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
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
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)
from xgboost import XGBClassifier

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
)

X = df.drop("heart_disease", axis=1)
y = df["heart_disease"]

print("Model input features:", X.columns.tolist())

# ======================================
# SPLIT + SCALE (same settings the app verifies against)
# ======================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
joblib.dump(scaler, MODELS_DIR / "scaler.pkl")

# ======================================
# ALL 9 ALGORITHMS
# ======================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(probability=True, random_state=42),
    "Naive Bayes": GaussianNB(),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
}

results = []
fitted = {}

for name, mdl in models.items():
    print(f"\n===== Training: {name} =====")
    mdl.fit(X_train_s, y_train)
    pred = mdl.predict(X_test_s)

    try:
        auc = float(roc_auc_score(y_test, mdl.predict_proba(X_test_s)[:, 1]))
    except Exception:
        auc = None

    row = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "auc": auc,
        "file": re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") + ".pkl",
    }
    results.append(row)
    fitted[name] = mdl

    joblib.dump(mdl, ALL_MODELS_DIR / row["file"])
    print(f"Accuracy: {row['accuracy']:.4f}")
    print(classification_report(y_test, pred))

# ======================================
# PICK THE BEST (accuracy, then F1, then AUC as tie-breakers)
# ======================================
best = max(
    results,
    key=lambda r: (r["accuracy"], r["f1"], r["auc"] if r["auc"] is not None else 0),
)

joblib.dump(fitted[best["model"]], MODELS_DIR / "best_model.pkl")

with open(MODELS_DIR / "model_comparison.json", "w") as f:
    json.dump(
        {
            "best_model": best["model"],
            "test_size": 0.2,
            "random_state": 42,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "results": results,
        },
        f,
        indent=2,
    )

# ======================================
# SUMMARY
# ======================================
summary = pd.DataFrame(results).drop(columns="file").sort_values(
    "accuracy", ascending=False
)
print("\n===== FINAL COMPARISON =====")
print(summary.to_string(index=False))
print(f"\nBest model: {best['model']}  (accuracy {best['accuracy']:.4f})")
print("Saved: models/best_model.pkl, models/scaler.pkl, "
      "models/model_comparison.json, models/all_models/*.pkl")