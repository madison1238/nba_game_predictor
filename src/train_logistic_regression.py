
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
import joblib

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
    classification_report,
    roc_curve
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
PLOT_DIR = RESULTS_DIR / "plots" / "logistic_regression"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

X_val = pd.read_csv(DATA_DIR / "X_val.csv")
y_val = pd.read_csv(DATA_DIR / "y_val.csv").squeeze()

print("Datasets loaded!")
print(f"Training shape: {X_train.shape}")
print(f"Validation shape: {X_val.shape}")



model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

print("\nTraining Logistic Regression...")
model.fit(X_train, y_train)

print("Training complete!")


y_pred = model.predict(X_val)
y_prob = model.predict_proba(X_val)[:, 1]



accuracy = accuracy_score(y_val, y_pred)
precision = precision_score(y_val, y_pred)
recall = recall_score(y_val, y_pred)
f1 = f1_score(y_val, y_pred)
roc_auc = roc_auc_score(y_val, y_prob)
brier = brier_score_loss(y_val, y_prob)

print("\n" + "=" * 50)
print("LOGISTIC REGRESSION - VALIDATION RESULTS")
print("=" * 50)

print(f"Accuracy:    {accuracy:.4f}")
print(f"Precision:   {precision:.4f}")
print(f"Recall:      {recall:.4f}")
print(f"F1 Score:    {f1:.4f}")
print(f"ROC-AUC:     {roc_auc:.4f}")
print(f"Brier Score: {brier:.4f}")

cm = confusion_matrix(y_val, y_pred)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_val, y_pred))


model_path = MODEL_DIR / "logistic_regression.joblib"
joblib.dump(model, model_path)

print(f"\nModel saved to: {model_path}")


metrics = {
    "Model": "Logistic Regression",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "ROC_AUC": roc_auc,
    "Brier_Score": brier
}

comparison_path = RESULTS_DIR / "model_comparison.csv"
new_results = pd.DataFrame([metrics])
if comparison_path.exists():
    existing_results = pd.read_csv(comparison_path)
    existing_results = existing_results[
        existing_results["Model"] != "Logistic Regression"
    ]

    results = pd.concat(
        [existing_results, new_results],
        ignore_index=True
    )
else:
    results = new_results

results.to_csv(comparison_path, index=False)

print(f"Metrics saved to: {comparison_path}")

fig, ax = plt.subplots(figsize=(7, 6))

image = ax.imshow(cm, interpolation="nearest")

ax.set_title("Logistic Regression - Confusion Matrix")
ax.set_xlabel("Predicted Outcome")
ax.set_ylabel("Actual Outcome")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(["Away Win", "Home Win"])
ax.set_yticklabels(["Away Win", "Home Win"])

for row in range(2):
    for col in range(2):
        ax.text(
            col, row, f"{cm[row, col]:,}",
            ha="center",
            va="center",
            fontsize=13
        )

fig.colorbar(image, ax=ax)
fig.tight_layout()
fig.savefig(PLOT_DIR / "confusion_matrix.png", dpi=300)
plt.close(fig)



metric_names = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

metric_values = [
    accuracy,
    precision,
    recall,
    f1,
    roc_auc
]

fig, ax = plt.subplots(figsize=(9, 6))

bars = ax.bar(metric_names, metric_values)

ax.set_title("Logistic Regression - Validation Metrics")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)

ax.bar_label(bars, fmt="%.3f", padding=3)

fig.tight_layout()
fig.savefig(PLOT_DIR / "metrics_comparison.png", dpi=300)
plt.close(fig)



false_positive_rate, true_positive_rate, thresholds = roc_curve(
    y_val, y_prob
)

fig, ax = plt.subplots(figsize=(7, 6))

ax.plot(
    false_positive_rate,
    true_positive_rate,
    label=f"Logistic Regression (AUC = {roc_auc:.3f})"
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

ax.set_title("Logistic Regression - ROC Curve")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(PLOT_DIR / "roc_curve.png", dpi=300)
plt.close(fig)



fig, ax = plt.subplots(figsize=(9, 6))

ax.hist(
    y_prob[y_val.to_numpy() == 0],
    bins=20,
    alpha=0.6,
    label="Actual Away Wins"
)

ax.hist(
    y_prob[y_val.to_numpy() == 1],
    bins=20,
    alpha=0.6,
    label="Actual Home Wins"
)

ax.axvline(
    0.5,
    linestyle="--",
    label="Classification Threshold (0.5)"
)

ax.set_title("Predicted Home-Win Probabilities")
ax.set_xlabel("Predicted Probability of Home Win")
ax.set_ylabel("Number of Games")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(PLOT_DIR / "probability_distribution.png", dpi=300)
plt.close(fig)


fig, ax = plt.subplots(figsize=(6, 5))

bar = ax.bar(["Brier Score"], [brier])
ax.set_title("Logistic Regression - Brier Score")
ax.set_ylabel("Score (Lower is Better)")
ax.set_ylim(0, 1)
ax.bar_label(bar, fmt="%.4f", padding=3)

fig.tight_layout()
fig.savefig(PLOT_DIR / "brier_score.png", dpi=300)
plt.close(fig)

print("\nAll plots saved to:", PLOT_DIR)
print("Evaluation complete!")

