
import pandas as pd
import joblib
from pathlib import Path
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
    classification_report
)



DATA_DIR = Path("../data/processed")
MODEL_DIR = Path("../models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")

X_val = pd.read_csv(DATA_DIR / "X_val.csv")
y_val = pd.read_csv(DATA_DIR / "y_val.csv").squeeze("columns")

print("Datasets loaded!")
print(f"Training shape: {X_train.shape}")
print(f"Validation shape: {X_val.shape}")


model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])


print("\nTraining Logistic Regression...")

model.fit(X_train, y_train)
print("Training complete!")


predictions = model.predict(X_val)
probabilities = model.predict_proba(X_val)[:, 1]

print("\n" + "=" * 50)
print("LOGISTIC REGRESSION - VALIDATION RESULTS")
print("=" * 50)

print(f"Accuracy:  {accuracy_score(y_val, predictions):.4f}")
print(f"Precision: {precision_score(y_val, predictions):.4f}")
print(f"Recall:    {recall_score(y_val, predictions):.4f}")
print(f"F1 Score:  {f1_score(y_val, predictions):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_val, probabilities):.4f}")
print(f"Brier Score: {brier_score_loss(y_val, probabilities):.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions))
print("\nClassification Report:")
print(classification_report(y_val, predictions))

model_path = MODEL_DIR / "logistic_regression.joblib"

joblib.dump(model, model_path)

print(f"\nModel saved to: {model_path}")
