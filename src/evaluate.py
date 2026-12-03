
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)
import joblib


PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models" / "seed_testing"
RESULTS_DIR = PROJECT_DIR / "results" / "test_evaluation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 123, 456]
DEVICE = torch.device("cpu")




class NBAGamePredictor(nn.Module):
    def __init__(self, input_size, hidden_layers, dropout_rate=0.2):
        super().__init__()
        layers = []
        previous_size = input_size
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(previous_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            previous_size = hidden_size
        layers.append(nn.Linear(previous_size, 1))
        self.network = nn.Sequential(*layers)
    def forward(self, x):
        return self.network(x)




print("\n" + "=" * 65)
print("LOADING TEST DATA")
print("=" * 65)

X_test = pd.read_csv(DATA_DIR / "X_test.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0]

y_test = y_test.to_numpy().astype(int)

print(f"Test samples: {len(X_test):,}")
print(f"Number of features: {X_test.shape[1]}")
print(f"Home win percentage: {y_test.mean() * 100:.2f}%")




def evaluate_model(seed):

    print("\n" + "=" * 65)
    print(f"EVALUATING SGD MODEL - SEED {seed}")
    print("=" * 65)

    experiment_dir = MODEL_DIR / f"sgd_{seed}"

    checkpoint_path = experiment_dir / "nba_neural_network.pth"
    imputer_path = experiment_dir / "neural_network_imputer.joblib"
    scaler_path = experiment_dir / "neural_network_scaler.joblib"



    checkpoint = torch.load( checkpoint_path, map_location=DEVICE, weights_only=False)

    model = NBAGamePredictor( input_size=checkpoint["input_size"],hidden_layers=checkpoint["hidden_layers"], dropout_rate=checkpoint["dropout_rate"])

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    print(f"Best validation epoch: {checkpoint['epoch']}")
    print(f"Best validation loss: {checkpoint['validation_loss']:.6f}")
    print(f"Optimizer: {checkpoint['optimizer']}")


    imputer = joblib.load(imputer_path)
    scaler = joblib.load(scaler_path)

    X_imputed = imputer.transform(X_test)
    X_scaled = scaler.transform(X_imputed)

    X_tensor = torch.tensor(X_scaled,dtype=torch.float32,device=DEVICE )

    with torch.no_grad():
        logits = model(X_tensor)
        probabilities = torch.sigmoid(logits).cpu().numpy().flatten()

    predictions = (probabilities >= 0.5).astype(int)


    metrics = {
        "Seed": seed,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1 Score": f1_score(y_test, predictions, zero_division=0),
        "ROC AUC": roc_auc_score(y_test, probabilities),
        "Log Loss": log_loss(y_test, probabilities)
    }

    print("\nEvaluation Results:")

    for metric, value in metrics.items():
        if metric != "Seed":
            print(f"{metric:<15}: {value:.4f}")



    predictions_df = pd.DataFrame({
        "Actual": y_test,
        "Predicted": predictions,
        "Home Win Probability": probabilities
    })

    predictions_df.to_csv( RESULTS_DIR / f"predictions_seed_{seed}.csv", index=False )
    return metrics, predictions, probabilities


all_metrics = []
all_predictions = {}
all_probabilities = {}

for seed in SEEDS:
    metrics, predictions, probabilities = evaluate_model(seed)
    all_metrics.append(metrics)
    all_predictions[seed] = predictions
    all_probabilities[seed] = probabilities




results_df = pd.DataFrame(all_metrics)
results_df.to_csv(RESULTS_DIR / "test_metrics_summary.csv", index=False)

print("\n" + "=" * 65)
print("FINAL TEST RESULTS")
print("=" * 65)

print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))



fig, ax = plt.subplots(figsize=(9, 7))

for seed in SEEDS:
    probabilities = all_probabilities[seed]
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    auc = roc_auc_score(y_test, probabilities)
    ax.plot( fpr,tpr, label=f"SGD Seed {seed} (AUC = {auc:.4f})")

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

ax.set_title("ROC Curves - SGD Models")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "roc_curves.png",
    dpi=300
)

plt.close()




fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, seed in zip(axes, SEEDS):
    cm = confusion_matrix(y_test,all_predictions[seed])
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Away Win", "Home Win"])
    display.plot(ax=ax,cmap="Blues",colorbar=False )
    ax.set_title(f"SGD Seed {seed}")

plt.suptitle("Confusion Matrices - Test Set", fontsize=16)

plt.tight_layout()

plt.savefig(RESULTS_DIR / "confusion_matrices.png",dpi=300)
plt.close()



print("\n" + "=" * 65)
print("TEST EVALUATION COMPLETE")
print("=" * 65)

print(f"Results saved to: {RESULTS_DIR}")
