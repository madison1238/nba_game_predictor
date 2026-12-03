import csv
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

RANDOM_SEED = 456
BATCH_SIZE = 128
LEARNING_RATE = 0.001
EPOCHS = 100
DROPOUT_RATE = 0.2
OPTIMIZER_NAME = "rmsprop"  # "adam", "sgd", or "rmsprop"
WEIGHT_DECAY = 0.01

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

PROJECT_DIR = Path(__file__).resolve().parent.parent

EXPERIMENT_NAME = "rmsprop_s_456"
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models" / "seed_testing" / EXPERIMENT_NAME
RESULTS_DIR = PROJECT_DIR / "results" / "seed_testing" / EXPERIMENT_NAME

PLOT_DIR = RESULTS_DIR / "plots"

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



def create_optimizer(model):
    if OPTIMIZER_NAME == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY
        )

    elif OPTIMIZER_NAME == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=LEARNING_RATE,
            momentum=0.9,
            weight_decay=WEIGHT_DECAY
        )

    elif OPTIMIZER_NAME == "rmsprop":
        return torch.optim.RMSprop(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY
        )

    else:
        raise ValueError(f"Unknown optimizer: {OPTIMIZER_NAME}")



INPUT_SIZE = X_train_tensor.shape[1]
HIDDEN_LAYERS = [ 64, 32]

model = NBAGamePredictor(input_size=INPUT_SIZE,hidden_layers=HIDDEN_LAYERS,dropout_rate=DROPOUT_RATE)
model = model.to(DEVICE)

print("\nNeural Network Architecture:")
print(model)
total_parameters = sum(parameter.numel()for parameter in model.parameters())
print(f"\nTotal trainable parameters: {total_parameters:,}")


def train_one_epoch(model, train_loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    for features, labels in train_loader:
        features = features.to(DEVICE)
        labels = labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        batch_size = features.size(0)
        total_loss += loss.item() * batch_size
        probabilities = torch.sigmoid(outputs)
        predictions = (probabilities >= 0.5).float()
        correct_predictions += (predictions == labels).sum().item()
        total_samples += batch_size
    average_loss = total_loss / total_samples
    accuracy = correct_predictions / total_samples
    return average_loss, accuracy


def validate(model, validation_loader, criterion):
    model.eval()
    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    with torch.no_grad():
        for features, labels in validation_loader:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(features)
            loss = criterion(outputs, labels)
            batch_size = features.size(0)
            total_loss += loss.item() * batch_size
            probabilities = torch.sigmoid(outputs)
            predictions = (probabilities >= 0.5).float()
            correct_predictions += (predictions == labels).sum().item()
            total_samples += batch_size
    average_loss = total_loss / total_samples
    accuracy = correct_predictions / total_samples
    return average_loss, accuracy



def calculate_accuracy(model, data_loader):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            outputs = model(X_batch)
            predictions = (torch.sigmoid(outputs) >= 0.5).float()

            correct += (predictions == y_batch).sum().item()
            total += y_batch.size(0)

    return correct / total




def train_model():
    print("\n" + "=" * 55)
    print("TRAINING NBA GAME PREDICTOR")
    print("=" * 55)
    model = NBAGamePredictor(input_size=INPUT_SIZE,hidden_layers=HIDDEN_LAYERS,dropout_rate=DROPOUT_RATE).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = create_optimizer(model)
    best_validation_loss = float("inf")
    best_epoch = 0
    model_path = MODEL_DIR / "nba_neural_network.pth"

    training_losses = []
    validation_losses = []

    training_accuracies = []
    validation_accuracies = []

    learning_rates = []

    print(f"\nArchitecture: {HIDDEN_LAYERS}")
    print(f"Optimizer: {OPTIMIZER_NAME}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Weight Decay: {WEIGHT_DECAY}")
    print(f"Dropout: {DROPOUT_RATE}")

    with open (f"{RESULTS_DIR}/model_info.txt", 'w') as f:
        f.write(f"\nArchitecture: {HIDDEN_LAYERS}\n")
        f.write(f"Optimizer: {OPTIMIZER_NAME}\n")
        f.write(f"Learning rate: {LEARNING_RATE}\n")
        f.write(f"Epochs: {EPOCHS}\n")
        f.write(f"Batch size: {BATCH_SIZE}\n")
        f.write(f"Weight Decay: {WEIGHT_DECAY}\n")
        f.write(f"Dropout: {DROPOUT_RATE}\n")



    for epoch in range(EPOCHS):
        training_loss, _ = train_one_epoch(model, train_loader, optimizer, criterion)
        validation_loss, _ = validate(model, val_loader, criterion)

        training_accuracy = calculate_accuracy(model, train_loader)
        validation_accuracy = calculate_accuracy(model, val_loader)
        current_lr = optimizer.param_groups[0]["lr"]
        training_losses.append(training_loss)
        validation_losses.append(validation_loss)

        training_accuracies.append(training_accuracy)
        validation_accuracies.append(validation_accuracy)

        learning_rates.append(current_lr)

        print(
            f"Epoch [{epoch + 1:03d}/{EPOCHS}] | "
            f"Train Loss: {training_loss:.5f} | "
            f"Val Loss: {validation_loss:.5f} | "
            f"Train Acc: {training_accuracy * 100:.2f}% | "
            f"Val Acc: {validation_accuracy * 100:.2f}%",
            flush=True
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch + 1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": best_epoch,
                    "validation_loss": best_validation_loss,
                    "input_size": INPUT_SIZE,
                    "hidden_layers": HIDDEN_LAYERS,
                    "dropout_rate": DROPOUT_RATE,
                    "learning_rate": LEARNING_RATE,
                    "optimizer": OPTIMIZER_NAME,
                    "seed": RANDOM_SEED,
                    "weight_decay": WEIGHT_DECAY,
                    "batch_size": BATCH_SIZE
                },
                model_path
            )

            print("  Saved new best model!", flush=True)



    history_path = RESULTS_DIR / "neural_network_history.csv"
    with open(history_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Epoch",
            "Training Loss",
            "Validation Loss",
            "Training Accuracy",
            "Validation Accuracy",
            "Learning Rate"
        ])

        for epoch in range(EPOCHS):
            writer.writerow([
                epoch + 1,
                training_losses[epoch],
                validation_losses[epoch],
                training_accuracies[epoch],
                validation_accuracies[epoch],
                learning_rates[epoch]
            ])

    plot_model_history(training_losses, validation_losses)
    plot_accuracy_history(training_accuracies,validation_accuracies)

    print("\n" + "=" * 55)
    print("TRAINING COMPLETE")
    print("=" * 55)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_validation_loss:.6f}")
    print(f"Saved model: {model_path}")
    print(f"Training history: {history_path}")

    return model_path



def plot_model_history(training_losses, validation_losses):
    epochs = range(1, len(training_losses) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, training_losses,label="Training Loss")
    plt.plot( epochs, validation_losses,linestyle=":",label="Validation Loss")

    best_epoch = validation_losses.index( min(validation_losses)) + 1
    best_loss = min(validation_losses)
    plt.scatter(best_epoch, best_loss, marker="o", s=70,label=f"Best Validation Loss (Epoch {best_epoch})" )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("NBA Neural Network Training and Validation Loss")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plot_path = PLOT_DIR / "training_loss.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved loss plot: {plot_path}")




def plot_accuracy_history(training_accuracies, validation_accuracies):
    epochs = range(1, len(training_accuracies) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs,[accuracy * 100 for accuracy in training_accuracies],label="Training Accuracy")

    plt.plot(epochs,[accuracy * 100 for accuracy in validation_accuracies],linestyle=":",label="Validation Accuracy")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("NBA Neural Network Training and Validation Accuracy")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plot_path = PLOT_DIR / "training_accuracy.png"

    plt.savefig(plot_path, dpi=300)
    plt.close()

    print(f"Saved accuracy plot: {plot_path}")


if __name__ == "__main__":
    train_model()