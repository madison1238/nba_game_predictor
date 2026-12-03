
import pandas as pd
import numpy as np
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent


OPTIMIZERS = ["adam", "sgd", "rmsprop"]
SEEDS = [42, 123, 456]



all_results = []

for optimizer in OPTIMIZERS:
    for seed in SEEDS:

        experiment_name = f"{optimizer}_s_{seed}"
        csv_path = PROJECT_DIR / experiment_name / "neural_network_history.csv"

        if not csv_path.exists():
            print(f"WARNING: Missing file: {csv_path}")
            continue

        history = pd.read_csv(csv_path)

        best_loss_index = history["Validation Loss"].idxmin()
        best_loss_row = history.loc[best_loss_index]

        best_accuracy_index = history["Validation Accuracy"].idxmax()
        best_accuracy_row = history.loc[best_accuracy_index]

        final_row = history.iloc[-1]
        all_results.append({
            "Optimizer": optimizer.upper(),
            "Seed": seed,
            "Best Validation Accuracy":best_accuracy_row["Validation Accuracy"],
            "Best Accuracy Epoch":int(best_accuracy_row["Epoch"]),
            "Best Validation Loss":best_loss_row["Validation Loss"],
            "Best Loss Epoch":int(best_loss_row["Epoch"]),
            "Final Validation Accuracy":final_row["Validation Accuracy"],
            "Final Validation Loss":final_row["Validation Loss"]
        })



results_df = pd.DataFrame(all_results)

if results_df.empty:
    raise ValueError("No experiment CSV files were found. Check your folder names.")

print("\n" + "=" * 75)
print("INDIVIDUAL EXPERIMENT RESULTS")
print("=" * 75)

print(results_df.round(4).to_string(index=False))



summary = results_df.groupby("Optimizer").agg(
    Runs=("Seed", "count"),
    Mean_Best_Val_Accuracy=("Best Validation Accuracy", "mean"),
    Std_Best_Val_Accuracy=("Best Validation Accuracy", "std"),
    Mean_Best_Val_Loss=("Best Validation Loss", "mean"),
    Std_Best_Val_Loss=("Best Validation Loss", "std"),

    Mean_Final_Val_Accuracy=("Final Validation Accuracy", "mean"),
    Std_Final_Val_Accuracy=("Final Validation Accuracy", "std"),

    Mean_Final_Val_Loss=("Final Validation Loss", "mean"),
    Std_Final_Val_Loss=("Final Validation Loss", "std")
).reset_index()

summary = summary.sort_values(
    by="Mean_Best_Val_Loss",
    ascending=True
)

print("\n" + "=" * 75)
print("OPTIMIZER COMPARISON ACROSS SEEDS")
print("=" * 75)

print(summary.round(4).to_string(index=False))


output_path = PROJECT_DIR / "optimizer_comparison.csv"
summary.to_csv(output_path, index=False)

individual_path = PROJECT_DIR / "individual_experiment_results.csv"
results_df.to_csv(individual_path, index=False)

print("\nSaved summary to:", output_path)
print("Saved individual results to:", individual_path)
