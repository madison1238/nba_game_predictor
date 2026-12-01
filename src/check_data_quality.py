
import csv
from collections import Counter, defaultdict
from pathlib import Path

DATA_DIR = Path("../data/raw")


def load_csv(filename):
    with (DATA_DIR / filename).open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


games = load_csv("Games.csv")
stats = load_csv("TeamStatistics.csv")

# Index games by ID
games_by_id = {row["gameId"]: row for row in games}

# Group team statistics by game ID
stats_by_game = defaultdict(list)

for row in stats:
    stats_by_game[row["gameId"]].append(row)


print("=" * 60)
print("GAMES WITH MORE THAN TWO TEAM STATISTICS ROWS")
print("=" * 60)

for game_id, rows in stats_by_game.items():
    if len(rows) != 2:
        print(f"\nGame ID: {game_id}")
        print("Game record:", games_by_id.get(game_id))

        for row in rows:
            print({
                "team": row["teamName"],
                "teamId": row["teamId"],
                "home": row["home"],
                "gameType": row["gameType"]
            })


print("\n" + "=" * 60)
print("MISSING WIN VALUES")
print("=" * 60)

missing_win = [
    row for row in stats
    if not row["win"].strip()
]

print("Number of missing win values:", len(missing_win))

for row in missing_win[:10]:
    print({
        "gameId": row["gameId"],
        "team": row["teamName"],
        "teamId": row["teamId"],
        "home": row["home"],
        "teamScore": row["teamScore"],
        "opponentScore": row["opponentScore"]
    })


print("\n" + "=" * 60)
print("GAME DATE RANGE")
print("=" * 60)

dates = sorted(row["gameDate"] for row in games if row["gameDate"])

print("Earliest game:", dates[0])
print("Latest game:", dates[-1])


print("\n" + "=" * 60)
print("REGULAR SEASON DATA")
print("=" * 60)

regular_games = [
    row for row in games
    if row["gameType"] == "Regular Season"
]

regular_ids = {row["gameId"] for row in regular_games}

print("Regular-season games:", len(regular_games))
print("Regular-season team-stat rows:",
      sum(len(stats_by_game[g]) for g in regular_ids))


print("\n" + "=" * 60)
print("GAME TYPE MISMATCHES")
print("=" * 60)

mismatches = []

for game_id, rows in stats_by_game.items():
    game = games_by_id.get(game_id)

    if game is None:
        continue

    for row in rows:
        if row["gameType"] and row["gameType"] != game["gameType"]:
            mismatches.append((game_id, game["gameType"], row["gameType"]))

print("Number of mismatches:", len(mismatches))
print("Examples:", mismatches[:10])


print("\n" + "=" * 60)
print("NON-STANDARD GAME TYPES")
print("=" * 60)

game_type_counts = Counter(
    row["gameType"] for row in games
)

for game_type, count in game_type_counts.items():
    if game_type not in ("Regular Season", "RegularSeason"):
        matching_games = [
            row for row in games
            if row["gameType"] == game_type
        ]

        dates = [
            row["gameDate"][:10]
            for row in matching_games
            if row["gameDate"]
        ]

        print(
            f"{game_type}: {count} games | "
            f"Dates: {min(dates) if dates else 'N/A'} "
            f"to {max(dates) if dates else 'N/A'}"
        )

print("\n" + "=" * 60)
print("VALID TEAM-STAT ROW COUNTS")
print("=" * 60)

valid_rows_by_game = defaultdict(list)

for row in stats:
    if row["teamId"] != "0" and row["teamId"].strip():
        valid_rows_by_game[row["gameId"]].append(row)

included_games = [
    row for row in games
    if row["gameType"].replace(" ", "").lower()
    in ("regularseason", "nbaemiratescup")
]

included_ids = {row["gameId"] for row in included_games}

row_counts = Counter(
    len(valid_rows_by_game[game_id])
    for game_id in included_ids
)

print("Included games:", len(included_ids))
print("Valid team-stat rows per game:", dict(row_counts))

print("Games without exactly two valid rows:")
for game_id in included_ids:
    if len(valid_rows_by_game[game_id]) != 2:
        print(game_id, len(valid_rows_by_game[game_id]))

