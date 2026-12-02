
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

atlanta = team_games[team_games["teamId"] == "1610612737"]
print("\nAtlanta Hawks rest days:")
print(
    atlanta[[
        "gameDateTimeEst",
        "previousGameDate",
        "restDays"
    ]].head(12)
)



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

atlanta = team_games[team_games["teamId"] == "1610612737"]
print("\nAtlanta Hawks rolling statistics:")
print(
    atlanta[[
        "gameDate",
        "win",
        "last5_winPct",
        "last10_winPct",
        "pointsFor",
        "last5_pointsFor",
        "last10_pointsFor"
    ]].head(12)
)

print("\nSeason-to-date features calculated!")
print("\nAtlanta Hawks season statistics:")
print(
    atlanta[[
        "gameDate",
        "season",
        "win",
        "season_winPct",
        "pointsFor",
        "season_pointsFor"
    ]].head(12)
)

print("\nTeam-game dataset created!")
print(f"Rows: {len(team_games)}")
print(f"Unique teams: {team_games['teamId'].nunique()}")
print(f"Expected rows: {len(games) * 2}")

print("\nPreview:")
print(team_games.head())
