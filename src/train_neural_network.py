import csv
import pandas as pd
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

import joblib
import matplotlib.pyplot as plt

RANDOM_SEED = 42
BATCH_SIZE = 128
LEARNING_RATE = 0.001
EPOCHS = 100
DROPOUT_RATE = 0.2

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

PLOT_DIR = RESULTS_DIR / "plots" / "neural_network"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

print("\nLoading datasets...")

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").iloc[:, 0]
X_val = pd.read_csv(DATA_DIR / "X_val.csv")
y_val = pd.read_csv(DATA_DIR / "y_val.csv").iloc[:, 0]


print("\nDataset shapes:")
print(f"Training features:   {X_train.shape}")
print(f"Training labels:     {y_train.shape}")
print(f"Validation features: {X_val.shape}")
print(f"Validation labels:   {y_val.shape}")
print(f"\nNumber of input features: {X_train.shape[1]}")
print("\nHome win percentages:")
print(f"Training:   {y_train.mean() * 100:.2f}%")
print(f"Validation: {y_val.mean() * 100:.2f}%")


print("\nHandling missing values...")
imputer = SimpleImputer(strategy="median")
X_train_imputed = imputer.fit_transform(X_train)
X_val_imputed = imputer.transform(X_val)


print("Standardizing features...")
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_imputed)
X_val_scaled = scaler.transform(X_val_imputed)


joblib.dump(imputer, MODEL_DIR / "neural_network_imputer.joblib")
joblib.dump(scaler, MODEL_DIR / "neural_network_scaler.joblib")




X_train_tensor = torch.tensor(X_train_scaled,dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.to_numpy(),dtype=torch.float32).reshape(-1, 1)
X_val_tensor = torch.tensor(X_val_scaled,dtype=torch.float32)
y_val_tensor = torch.tensor(y_val.to_numpy(),dtype=torch.float32).reshape(-1, 1)


train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,shuffle=True
)

val_loader = DataLoader(val_dataset,batch_size=BATCH_SIZE,shuffle=False)


print("\nData preparation complete!")
print(f"Training batches:   {len(train_loader)}")
print(f"Validation batches: {len(val_loader)}")
print(f"Tensor device:      {X_train_tensor.device}")



class NBAGamePredictor(nn.Module):
    def __init__( self,input_size,hidden_layers,dropout_rate=0.2):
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




INPUT_SIZE = X_train_tensor.shape[1]
HIDDEN_LAYERS = [128, 64, 32]

model = NBAGamePredictor(input_size=INPUT_SIZE,hidden_layers=HIDDEN_LAYERS,dropout_rate=DROPOUT_RATE)
model = model.to(DEVICE)

print("\nNeural Network Architecture:")
print(model)
total_parameters = sum(parameter.numel()for parameter in model.parameters())
print(f"\nTotal trainable parameters: {total_parameters:,}")


#testing forward pass

sample_batch = next(iter(train_loader))[0].to(DEVICE)

model.eval()

with torch.no_grad():
    sample_output = model(sample_batch)

print("\nForward Pass Test:")
print(f"Input shape:  {sample_batch.shape}")
print(f"Output shape: {sample_output.shape}")

print("\nFirst 5 raw predictions:")
print(sample_output[:5])