
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path



PROJECT_DIR = Path(__file__).resolve().parent

PLOT_DIR = PROJECT_DIR / "optimizer_comparison_plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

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
            "Best Validation Accuracy":
                best_accuracy_row["Validation Accuracy"],
            "Best Accuracy Epoch":
                int(best_accuracy_row["Epoch"]),
            "Best Validation Loss":
                best_loss_row["Validation Loss"],
            "Best Loss Epoch":
                int(best_loss_row["Epoch"]),
            "Final Validation Accuracy":
                final_row["Validation Accuracy"],
            "Final Validation Loss":
                final_row["Validation Loss"]
        })
results_df = pd.DataFrame(all_results)
if results_df.empty:
    raise ValueError("No experiment CSV files were found.")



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

summary.to_csv( PROJECT_DIR / "optimizer_comparison.csv",index=False)
results_df.to_csv(PROJECT_DIR / "individual_experiment_results.csv",index=False)


fig, ax = plt.subplots(figsize=(9, 6))

ax.bar(
    summary["Optimizer"],
    summary["Mean_Best_Val_Accuracy"] * 100,

)

ax.set_title("Best Validation Accuracy by Optimizer")
ax.set_xlabel("Optimizer")
ax.set_ylabel("Validation Accuracy (%)")
ax.set_ylim(63.7, 64.3)
ax.grid(axis="y", alpha=0.3)

for i, value in enumerate(summary["Mean_Best_Val_Accuracy"]):
    ax.text(i,value * 100 + 0.015,f"{value * 100:.2f}%",ha="center")
plt.tight_layout()
plt.savefig(PLOT_DIR / "best_validation_accuracy.png", dpi=300)
plt.close()



fig, ax = plt.subplots(figsize=(9, 6))
ax.bar(
    summary["Optimizer"],
    summary["Mean_Best_Val_Loss"],

)
ax.set_title("Best Validation Loss by Optimizer")
ax.set_xlabel("Optimizer")
ax.set_ylabel("Validation Loss")
ax.set_ylim(0.639, 0.642)
ax.grid(axis="y", alpha=0.3)
for i, value in enumerate(summary["Mean_Best_Val_Loss"]):
    ax.text( i,value + 0.00005,f"{value:.4f}",ha="center")

plt.tight_layout()
plt.savefig(PLOT_DIR / "best_validation_loss.png", dpi=300)
plt.close()



fig, ax = plt.subplots(figsize=(10, 6))

for optimizer in ["ADAM", "SGD", "RMSPROP"]:

    optimizer_data = results_df[
        results_df["Optimizer"] == optimizer
    ].sort_values("Seed")

    ax.plot(
        optimizer_data["Seed"],
        optimizer_data["Best Validation Accuracy"] * 100,
        marker="o",
        linewidth=2,
        markersize=8,
        label=optimizer
    )

ax.set_title("Best Validation Accuracy Across Random Seeds")
ax.set_xlabel("Random Seed")
ax.set_ylabel("Best Validation Accuracy (%)")
ax.set_xticks(SEEDS)
ax.legend(title="Optimizer")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(PLOT_DIR / "accuracy_by_seed.png", dpi=300)
plt.close()



print("\n" + "=" * 75)
print("EXPERIMENT SUMMARY COMPLETE")
print("=" * 75)

print(f"\nCSV results saved to: {PROJECT_DIR}")
print(f"Plots saved to: {PLOT_DIR}")
for plot in PLOT_DIR.glob("*.png"):
    print("  -", plot.name)