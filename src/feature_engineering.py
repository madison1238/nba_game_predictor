
import pandas as pd
from pathlib import Path



DATA_DIR = Path("../data")
PROCESSED_DIR = DATA_DIR / "processed"

games = pd.read_csv(
    PROCESSED_DIR / "games_with_team_stats.csv",
    low_memory=False
)

print(f"Games loaded: {len(games)}")

games["gameDateTimeEst"] = pd.to_datetime(games["gameDateTimeEst"])
games["gameDate"] = pd.to_datetime(games["gameDate"])


stats = [
    "win",
    "teamScore",
    "opponentScore",
    "assists",
    "reboundsTotal",
    "turnovers",
    "fieldGoalsPercentage",
    "threePointersPercentage",
    "freeThrowsPercentage"
]

home_columns = {
    "gameId": "gameId",
    "gameDateTimeEst": "gameDateTimeEst",
    "gameDate": "gameDate",
    "hometeamId": "teamId"
}

for stat in stats:
    home_columns[f"home_{stat}"] = stat
home = games[list(home_columns.keys())].rename(
    columns=home_columns
)

home["isHome"] = 1
away_columns = {
    "gameId": "gameId",
    "gameDateTimeEst": "gameDateTimeEst",
    "gameDate": "gameDate",
    "awayteamId": "teamId"
}
for stat in stats:
    away_columns[f"away_{stat}"] = stat
away = games[list(away_columns.keys())].rename(
    columns=away_columns
)
away["isHome"] = 0


team_games = pd.concat([home, away], ignore_index=True)
team_games = team_games.rename(columns={
    "win": "win",
    "teamScore": "pointsFor",
    "opponentScore": "pointsAgainst"
})
team_games["teamId"] = team_games["teamId"].astype(str)


team_games["season"] = team_games["gameDate"].apply( lambda date: date.year + 1 if date.month >= 10 else date.year)

team_games = team_games.sort_values(["teamId", "gameDateTimeEst"]).reset_index(drop=True)

team_games["previousGameDate"] = (team_games.groupby("teamId")["gameDateTimeEst"].shift(1))

team_games["restDays"] = ( team_games["gameDateTimeEst"] - team_games["previousGameDate"]).dt.total_seconds() / (60 * 60 * 24)
print("\nRest days calculated!")

rolling_stats = [
    "win",
    "pointsFor",
    "pointsAgainst",
    "assists",
    "reboundsTotal",
    "turnovers",
    "fieldGoalsPercentage",
    "threePointersPercentage",
    "freeThrowsPercentage"
]


for window in [5, 10]:
    for stat in rolling_stats:
        feature_name = f"last{window}_{stat}"
        team_games[feature_name] =  team_games.groupby("teamId")[stat].transform(lambda values: values.shift(1).rolling(window=window,min_periods=1).mean())
        
team_games = team_games.rename(columns={
    "last5_win": "last5_winPct",
    "last10_win": "last10_winPct"
})



for stat in rolling_stats:
    feature_name = f"season_{stat}"
    team_games[feature_name] = (
        team_games.groupby(["teamId", "season"])[stat]
        .transform(
            lambda values: values.shift(1).expanding(
                min_periods=1
            ).mean()
        )
    )

team_games = team_games.rename(columns={"season_win": "season_winPct"})
print("\nRolling features calculated!")
print("\nSeason-to-date features calculated!")



feature_columns = [column for column in team_games.columns
    if column.startswith(("last5_", "last10_", "season_"))
]
feature_columns.append("restDays")
print("\nTotal features per team:", len(feature_columns))
print("Features:", feature_columns)
home_features = team_games[team_games["isHome"] == 1][["gameId", "teamId"] + feature_columns].copy()
away_features = team_games[team_games["isHome"] == 0][["gameId", "teamId"] + feature_columns].copy()
home_features = home_features.rename(columns={"teamId": "home_teamId", **{col: f"home_{col}" for col in feature_columns}})
away_features = away_features.rename(columns={"teamId": "away_teamId",**{col: f"away_{col}" for col in feature_columns}})


matchups = games[[
    "gameId",
    "gameDateTimeEst",
    "gameDate",
    "hometeamId",
    "awayteamId",
    "hometeamCity",
    "hometeamName",
    "awayteamCity",
    "awayteamName",
    "homeWin"
]].copy()

matchups["hometeamId"] = matchups["hometeamId"].astype(str)
matchups["awayteamId"] = matchups["awayteamId"].astype(str)

matchups = matchups.merge(
    home_features,
    left_on=["gameId", "hometeamId"],
    right_on=["gameId", "home_teamId"],
    how="left",
    validate="one_to_one"
)

matchups = matchups.merge(
    away_features,
    left_on=["gameId", "awayteamId"],
    right_on=["gameId", "away_teamId"],
    how="left",
    validate="one_to_one"
)

matchups = matchups.drop( columns=["home_teamId", "away_teamId"])


for feature in feature_columns:
    home_column = f"home_{feature}"
    away_column = f"away_{feature}"
    difference_column = f"diff_{feature}"
    matchups[difference_column] = (matchups[home_column] - matchups[away_column])

print("\nHome vs. away differences calculated!")


print("\n" + "=" * 50)
print("FINAL MATCHUP DATASET VALIDATION")
print("=" * 50)

print(f"Total games: {len(matchups)}")
print(f"Duplicate game IDs: {matchups['gameId'].duplicated().sum()}")

feature_missing = matchups[
    [f"home_{col}" for col in feature_columns] +
    [f"away_{col}" for col in feature_columns]
].isna().sum().sum()

print(f"Missing historical feature values: {feature_missing}")
print("\nFinal dataset shape:", matchups.shape)
matchups = matchups.sort_values(
    "gameDateTimeEst"
).reset_index(drop=True)





feature_columns = [
    col for col in matchups.columns
    if col.startswith(("home_", "away_", "diff_"))
]

missing_by_column = (
    matchups[feature_columns]
    .isna()
    .sum()
    .sort_values(ascending=False)
)
print("\nMissing values by feature:")
print(missing_by_column[missing_by_column > 0])

games_with_missing = matchups[
    feature_columns
].isna().any(axis=1).sum()

print(
    f"\nGames with at least one missing feature: "
    f"{games_with_missing}"
)

print(
    f"Games with no missing features: "
    f"{len(matchups) - games_with_missing}"
)

print("\nMISSING VALUES BY FEATURE GROUP")

for group in ["last5", "last10", "season", "restDays"]:
    columns = [
        col for col in feature_columns
        if group in col
    ]

    total_missing = matchups[columns].isna().sum().sum()

    print(f"{group}: {total_missing:,} missing values")


matchups = matchups.sort_values("gameDateTimeEst").reset_index(drop=True)

train_cutoff = matchups["gameDateTimeEst"].quantile(0.70)
validation_cutoff = matchups["gameDateTimeEst"].quantile(0.85)

print("\nCHRONOLOGICAL DATA SPLIT")
print(f"Training ends: {train_cutoff}")
print(f"Validation ends: {validation_cutoff}")

train = matchups[matchups["gameDateTimeEst"] <= train_cutoff]
validation = matchups[
    (matchups["gameDateTimeEst"] > train_cutoff) &
    (matchups["gameDateTimeEst"] <= validation_cutoff)
]
test = matchups[matchups["gameDateTimeEst"] > validation_cutoff]

print(f"\nTraining games: {len(train):,}")
print(f"Validation games: {len(validation):,}")
print(f"Testing games: {len(test):,}")


output_path = PROCESSED_DIR / "matchups_features.csv"
matchups.to_csv(output_path, index=False)
print(f"\nFinal dataset saved to: {output_path}")
print("\nDataset preview:")
print(matchups.head())
print("\nHome win distribution:")
print(matchups["homeWin"].value_counts(normalize=True) * 100)

