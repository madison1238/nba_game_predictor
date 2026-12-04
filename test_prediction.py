import pandas as pd

from src.prediction import (
    load_model,
    load_team_history,
    get_team_options,
    build_matchup_features,
    predict_matchup,
)

# Load the trained neural network along with the preprocessing tools
# (imputer, scaler, and feature column order) saved during training.
print("Loading model...")
model, imputer, scaler, feature_columns = load_model()

# Load historical NBA game data and organize it into team-level game histories.
print("Loading team history...")
games, team_games = load_team_history()

# Retrieve the available NBA teams so their IDs can be displayed as names.
teams = get_team_options(games)


home_team_id = "1610612738"  # Boston Celtics
away_team_id = "1610612742"  # Dallas Mavericks
prediction_date = "2026-12-10"

print("\nBuilding matchup features...")


# Generate the 84 pregame features using each team's historical statistics.
# Only games played before the prediction date are used.
features = build_matchup_features(
    team_games,
    home_team_id,
    away_team_id,
    prediction_date,
    feature_columns,
)

# Verify that the matchup has the expected feature dimensions
# and check whether any values are missing before prediction.
print("Feature shape:", features.shape)
print("Missing values:", features.isna().sum().sum())

print("\nPredicting matchup...")

# Apply the saved preprocessing steps and pass the features
# through the trained neural network to calculate win probabilities.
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



