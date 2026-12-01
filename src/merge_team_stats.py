import pandas as pd
from pathlib import Path

DATA_DIR = Path("../data")
PROCESSED_DIR = DATA_DIR / "processed"

games = pd.read_csv(PROCESSED_DIR / "games_clean.csv")
team_stats = pd.read_csv(DATA_DIR / "raw" / "TeamStatistics.csv")


print(f"Games loaded: {len(games)}")
print(f"Team-stat rows loaded: {len(team_stats)}")

stat_columns = [
    "gameId",
    "teamId",
    "win",
    "teamScore",
    "opponentScore",
    "assists",
    "blocks",
    "steals",
    "fieldGoalsPercentage",
    "threePointersPercentage",
    "freeThrowsPercentage",
    "reboundsDefensive",
    "reboundsOffensive",
    "reboundsTotal",
    "foulsPersonal",
    "turnovers",
    "plusMinusPoints"
]

team_stats = team_stats[team_stats["teamId"].notna() &(team_stats["teamId"] != 0)].copy()

team_stats = team_stats[team_stats["gameId"].isin(games["gameId"])].copy()

games["gameId"] = games["gameId"].astype(str)
games["hometeamId"] = games["hometeamId"].astype(str)
games["awayteamId"] = games["awayteamId"].astype(str)

team_stats["gameId"] = team_stats["gameId"].astype(str)
team_stats["teamId"] = team_stats["teamId"].astype(str)

team_stats["home"] = pd.to_numeric( team_stats["home"], errors="coerce")

home_stats = team_stats[team_stats["home"] == 1].copy()
away_stats = team_stats[team_stats["home"] == 0].copy()
print(f"Home team rows: {len(home_stats)}")
print(f"Away team rows: {len(away_stats)}")

home_stats = home_stats[stat_columns].copy()
away_stats = away_stats[stat_columns].copy()

home_stats = home_stats.rename(
    columns={
        column: f"home_{column}"
        for column in stat_columns
        if column != "gameId"
    }
)

away_stats = away_stats.rename(
    columns={
        column: f"away_{column}"
        for column in stat_columns
        if column != "gameId"
    }
)

merged = games.merge(
    home_stats,
    on="gameId",
    how="left",
    validate="one_to_one"
)

merged = merged.merge(
    away_stats,
    on="gameId",
    how="left",
    validate="one_to_one"
)

home_id_matches = (merged["home_teamId"] == merged["hometeamId"])
away_id_matches = ( merged["away_teamId"] == merged["awayteamId"])

print("\n" + "=" * 50)
print("MERGED DATASET VALIDATION")
print("=" * 50)

print("Total games:", len(merged))
print("Duplicate game IDs:", merged["gameId"].duplicated().sum())

print("Missing home team statistics:", merged["home_teamId"].isna().sum())
print("Missing away team statistics:", merged["away_teamId"].isna().sum())

print("Home team ID mismatches:", (~home_id_matches).sum())
print("Away team ID mismatches:", (~away_id_matches).sum())

print("\nMissing values in selected statistics:")
print(merged.isna().sum())

print("\nMerged dataset preview:")
print(merged.head())

output_path = PROCESSED_DIR / "games_with_team_stats.csv"
merged.to_csv(output_path, index=False)
print(f"\nMerged dataset saved to: {output_path}")
print("Final shape:", merged.shape)