
import pandas as pd
from pathlib import Path


DATA_DIR = Path("../data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)




print("Loading datasets...")
games = pd.read_csv(RAW_DIR / "Games.csv")
team_stats = pd.read_csv(RAW_DIR / "TeamStatistics.csv")

print(f"Games loaded: {len(games)}")
print(f"Team statistics loaded: {len(team_stats)}")




print("\nFiltering games...")

games["gameDate"] = pd.to_datetime(games["gameDate"])


game_types = (
    games["gameType"]
    .fillna("")
    .str.replace(r"\s+", "", regex=True)
    .str.lower()
)
included_types = {"regularseason", "nbaemiratescup"}
games = games[game_types.isin(included_types)].copy()

games = games[games["gameDate"] >= "2000-10-01"].copy()

games = games.dropna(subset=["winner", "hometeamId", "awayteamId"])
print(f"Games after filtering: {len(games)}")




print("\nCleaning team statistics...")
team_stats = team_stats[
    (team_stats["teamId"] != 0) &
    (team_stats["teamId"].notna())
].copy()

team_stats = team_stats[
    team_stats["gameId"].isin(games["gameId"])
].copy()

print(f"Valid team-stat rows: {len(team_stats)}")



rows_per_game = team_stats.groupby("gameId").size()
invalid_games = rows_per_game[rows_per_game != 2]
if not invalid_games.empty:
    raise ValueError(
        f"{len(invalid_games)} games do not have exactly two valid team-stat rows."
    )


# 1 = home team wins
# 0 = away team wins
games["homeWin"] = (
    games["winner"].astype(str) ==
    games["hometeamId"].astype(str)
).astype(int)




games = games.sort_values("gameDate").reset_index(drop=True)
output_path = PROCESSED_DIR / "games_clean.csv"
games.to_csv(output_path, index=False)
print("\nDataset successfully created!")
print(f"Saved to: {output_path}")
print(f"Total games: {len(games)}")

print("\nHome win distribution:")
print(games["homeWin"].value_counts())

print("\nDate range:")
print(games["gameDate"].min())
print(games["gameDate"].max())

print("\n" + "=" * 50)
print("FINAL DATASET VALIDATION")
print("=" * 50)

print("Duplicate games:", games["gameId"].duplicated().sum())

games["homeScore"] = pd.to_numeric(games["homeScore"], errors="coerce")
games["awayScore"] = pd.to_numeric(games["awayScore"], errors="coerce")

incorrect_labels = games[
    ((games["homeScore"] > games["awayScore"]) & (games["homeWin"] != 1)) |
    ((games["homeScore"] < games["awayScore"]) & (games["homeWin"] != 0))
]

print("Incorrect home-win labels:", len(incorrect_labels))

important_columns = [
    "gameId",
    "gameDate",
    "hometeamId",
    "awayteamId",
    "homeWin"
]

print("\nMissing values in important columns:")
print(games[important_columns].isna().sum())

print("\nWin percentages:")
print((games["homeWin"].value_counts(normalize=True) * 100).round(2))
