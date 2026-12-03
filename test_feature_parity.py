
import numpy as np
import pandas as pd

from src.prediction import (
    load_model,
    load_team_history,
    build_matchup_features,
)


print("Loading model...")
_, _, _, feature_columns = load_model()

print("Loading team history...")
_, team_history = load_team_history()

matchups = pd.read_csv(
    "data/processed/matchups_features.csv"
)

matchups["gameDate"] = pd.to_datetime(matchups["gameDate"]).dt.normalize()
matchups["gameDateTimeEst"] = pd.to_datetime(matchups["gameDateTimeEst"])



print("Finding a suitable historical matchup...")

selected_game = None

for _, game in matchups.iterrows():
    game_date = game["gameDate"]
    game_time = game["gameDateTimeEst"]

    home_id = str(game["hometeamId"])
    away_id = str(game["awayteamId"])

    same_day_games = team_history[
        (team_history["gameDate"] == game_date)
        & (team_history["gameDateTimeEst"] < game_time)
        & (
            (team_history["teamId"] == home_id)
            | (team_history["teamId"] == away_id)
        )
    ]

    if same_day_games.empty:
        selected_game = game
        break

if selected_game is None:
    raise RuntimeError("Could not find a suitable historical game.")

game_date = selected_game["gameDate"]
home_id = str(selected_game["hometeamId"])
away_id = str(selected_game["awayteamId"])

print("\nSelected matchup:")
print(f"Date: {game_date.date()}")
print(f"Home: {selected_game['hometeamCity']} {selected_game['hometeamName']}")
print(f"Away: {selected_game['awayteamCity']} {selected_game['awayteamName']}")


print("\nRebuilding matchup features...")

generated = build_matchup_features(
    team_history,
    home_id,
    away_id,
    game_date,
    feature_columns,
)

original = selected_game[feature_columns].astype(float)
generated_values = generated.iloc[0].astype(float)


regular_features = [
    col for col in feature_columns
    if not col.endswith("restDays")
]

rest_features = [
    col for col in feature_columns
    if col.endswith("restDays")
]

differences = (
    generated_values[regular_features]
    - original[regular_features]
).abs()

matches = np.isclose(
    generated_values[regular_features],
    original[regular_features],
    rtol=1e-7,
    atol=1e-8,
    equal_nan=True,
)

print("\n===== FEATURE PARITY RESULTS =====")
print(f"Total features: {len(feature_columns)}")
print(f"Regular features checked: {len(regular_features)}")
print(f"Matching features: {matches.sum()}")
print(f"Mismatched features: {(~matches).sum()}")
print("Maximum absolute difference:", differences.max(skipna=True))

if (~matches).any():
    print("\nFeatures with the largest differences:")
    print(
        differences.sort_values(ascending=False)
        .head(10)
        .to_string()
    )
else:
    print("\nAll non-rest-day features match!")

print("\n===== REST-DAY COMPARISON =====")

for feature in rest_features:
    print(
        f"{feature}: "
        f"original={original[feature]:.4f}, "
        f"generated={generated_values[feature]:.4f}, "
        f"difference={abs(original[feature] - generated_values[feature]):.4f}"
    )
