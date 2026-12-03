import pandas as pd

from src.prediction import (
    load_model,
    load_team_history,
    get_team_options,
    build_matchup_features,
    predict_matchup,
)

print("Loading model...")
model, imputer, scaler, feature_columns = load_model()

print("Loading team history...")
games, team_games = load_team_history()

teams = get_team_options(games)

print("\nAvailable teams:")
for team_id, name in teams.items():
    print(f"{team_id}: {name}")

# Example matchup
home_team_id = "1610612738"  # Boston Celtics
away_team_id = "1610612742"  # Dallas Mavericks
prediction_date = "2026-12-10"

print("\nBuilding matchup features...")

features = build_matchup_features(
    team_games,
    home_team_id,
    away_team_id,
    prediction_date,
    feature_columns,
)

print("Feature shape:", features.shape)
print("Missing values:", features.isna().sum().sum())

print("\nPredicting matchup...")

result = predict_matchup(
    model,
    imputer,
    scaler,
    features,
)

print("\n===== PREDICTION =====")
print("Home team:", teams[home_team_id])
print("Away team:", teams[away_team_id])
print("Date:", prediction_date)
print(f"Home win probability: {result['home_probability']:.2%}")
print(f"Away win probability: {result['away_probability']:.2%}")
print("Predicted winner:", result["predicted_winner"])

print("\n===== FEATURE PREVIEW =====")
print(features.T.to_string())

