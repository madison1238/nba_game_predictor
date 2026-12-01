
import csv
from collections import Counter
from pathlib import Path

DATA_DIR = Path("../data/raw")

games_file = DATA_DIR / "Games.csv"
stats_file = DATA_DIR / "TeamStatistics.csv"


def inspect_csv(filepath):
    print(f"\n{'=' * 55}")
    print(f"FILE: {filepath.name}")
    print("=" * 55)

    with filepath.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    print(f"Number of rows: {len(rows):,}")
    print(f"Number of columns: {len(reader.fieldnames)}")

    print("\nFirst 3 rows:")
    for row in rows[:3]:
        print(row)

    print("\nMissing values:")
    for column in reader.fieldnames:
        missing = sum(
            1 for row in rows
            if row[column] is None or row[column].strip() == ""
        )
        if missing:
            print(f"{column}: {missing:,}")

    return rows


games = inspect_csv(games_file)
stats = inspect_csv(stats_file)

game_ids = [row["gameId"] for row in games]
stats_game_ids = [row["gameId"] for row in stats]

print("\n" + "=" * 55)
print("DATA RELATIONSHIP CHECKS")
print("=" * 55)

print("Unique game IDs in Games.csv:", len(set(game_ids)))
print("Duplicate game IDs in Games.csv:", len(game_ids) - len(set(game_ids)))

stats_counts = Counter(stats_game_ids)

print("TeamStatistics rows per game:")
print(Counter(stats_counts.values()))

print("\nGame types:")
print(Counter(row["gameType"] for row in games))

print("\nTeamStatistics date example:")
print(stats[0]["gameDate"])

print("\nWinner examples:")
print(Counter(row["winner"] for row in games).most_common(10))
