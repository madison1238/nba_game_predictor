
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.metrics import roc_auc_score




PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models" / "seed_testing" / "sgd_123"
RESULTS_DIR = PROJECT_DIR / "results" / "feature_importance"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
NUM_REPEATS = 10
RANDOM_SEED = 123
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
print("LOADING VALIDATION DATA")
print("=" * 65)

X_val = pd.read_csv(DATA_DIR / "X_val.csv")
y_val = pd.read_csv(DATA_DIR / "y_val.csv").iloc[:, 0].to_numpy()

feature_names = X_val.columns.tolist()

print(f"Validation samples: {len(X_val):,}")
print(f"Number of features: {len(feature_names)}")



print("\n" + "=" * 65)
print("LOADING SGD MODEL - SEED 123")
print("=" * 65)

checkpoint_path = MODEL_DIR / "nba_neural_network.pth"

checkpoint = torch.load(checkpoint_path, map_location=DEVICE,weights_only=False)
model = NBAGamePredictor(input_size=checkpoint["input_size"],hidden_layers=checkpoint["hidden_layers"], dropout_rate=checkpoint["dropout_rate"])

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

imputer = joblib.load( MODEL_DIR / "neural_network_imputer.joblib")
scaler = joblib.load(MODEL_DIR / "neural_network_scaler.joblib")

print(f"Model loaded: seed {checkpoint['seed']}")
print(f"Architecture: {checkpoint['input_size']} -> {checkpoint['hidden_layers']} -> 1")




X_imputed = imputer.transform(X_val)
X_scaled = scaler.transform(X_imputed)
X_tensor = torch.tensor(
    X_scaled,
    dtype=torch.float32,
    device=DEVICE
)




def predict_probabilities(model, X):
    model.eval()
    with torch.inference_mode():
        logits = model(X)
        probabilities = torch.sigmoid(logits)
    return probabilities.cpu().numpy().flatten()



print("\n" + "=" * 65)
print("CALCULATING BASELINE PERFORMANCE")
print("=" * 65)

baseline_probabilities = predict_probabilities(model,X_tensor)
baseline_auc = roc_auc_score(y_val,baseline_probabilities)
print(f"Baseline validation ROC-AUC: {baseline_auc:.4f}")



print("\n" + "=" * 65)
print("CALCULATING PERMUTATION FEATURE IMPORTANCE")
print("=" * 65)

rng = np.random.default_rng(RANDOM_SEED)
importance_results = []
for feature_index, feature_name in enumerate(feature_names):
    auc_drops = []
    for repeat in range(NUM_REPEATS):

        X_permuted = X_scaled.copy()
        shuffled_values = X_permuted[:, feature_index].copy()
        rng.shuffle(shuffled_values)
        X_permuted[:, feature_index] = shuffled_values

        X_permuted_tensor = torch.tensor(
            X_permuted,
            dtype=torch.float32,
            device=DEVICE
        )
        probabilities = predict_probabilities( model, X_permuted_tensor)
        permuted_auc = roc_auc_score( y_val, probabilities)
        auc_drop = baseline_auc - permuted_auc
        auc_drops.append(auc_drop)
    mean_importance = np.mean(auc_drops)
    std_importance = np.std(auc_drops)
    importance_results.append({
        "Feature": feature_name,
        "Importance": mean_importance,
        "Standard Deviation": std_importance
    })

    print(
        f"{feature_name:<40}"
        f" Importance: {mean_importance:.5f}"
    )



importance_df = pd.DataFrame(importance_results)
importance_df = importance_df.sort_values(by="Importance", ascending=False).reset_index(drop=True)
importance_df.to_csv(RESULTS_DIR / "permutation_feature_importance.csv",index=False)

print("\n" + "=" * 65)
print("TOP 20 MOST IMPORTANT FEATURES")
print("=" * 65)

print(
    importance_df.head(20).to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)



top_features = importance_df.head(20).sort_values(by="Importance", ascending=True)
fig, ax = plt.subplots(figsize=(12, 9))
ax.barh(
    top_features["Feature"],
    top_features["Importance"],
    xerr=top_features["Standard Deviation"],
    capsize=3
)

ax.axvline(0, linestyle="--", linewidth=1)
ax.set_title( "Permutation Feature Importance - SGD Model",fontsize=16)
ax.set_xlabel("Decrease in Validation ROC-AUC")
ax.set_ylabel("Feature")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "permutation_feature_importance.png",dpi=300)
plt.close()


print("\n" + "=" * 65)
print("FEATURE IMPORTANCE ANALYSIS COMPLETE")
print("=" * 65)

print(f"Results saved to: {RESULTS_DIR}")
