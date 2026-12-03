
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models" / "seed_testing" / "sgd_123"
DEVICE = torch.device("cpu")

STATS = [
    "win",
    "teamScore",
    "opponentScore",
    "assists",
    "reboundsTotal",
    "turnovers",
    "fieldGoalsPercentage",
    "threePointersPercentage",
    "freeThrowsPercentage",
]

ROLLING_STATS = [
    "win",
    "teamScore",
    "opponentScore",
    "assists",
    "reboundsTotal",
    "turnovers",
    "fieldGoalsPercentage",
    "threePointersPercentage",
    "freeThrowsPercentage",
]


class NBAGamePredictor(nn.Module):
    def __init__(self, input_size, hidden_layers, dropout_rate=0.2):
        super().__init__()
        layers = []
        previous_size = input_size
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(previous_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            previous_size = hidden_size
        layers.append(nn.Linear(previous_size, 1))
        self.network = nn.Sequential(*layers)
    def forward(self, x):
        return self.network(x)


def load_model():
    checkpoint_path = MODEL_DIR / "nba_neural_network.pth"
    imputer_path = MODEL_DIR / "neural_network_imputer.joblib"
    scaler_path = MODEL_DIR / "neural_network_scaler.joblib"
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )
    model = NBAGamePredictor(
        input_size=checkpoint["input_size"],
        hidden_layers=checkpoint["hidden_layers"],
        dropout_rate=checkpoint["dropout_rate"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    imputer = joblib.load(imputer_path)
    scaler = joblib.load(scaler_path)

    feature_columns = pd.read_csv(
        DATA_DIR / "X_train.csv",
        nrows=0,
    ).columns.tolist()
    return model, imputer, scaler, feature_columns


def load_team_history():
    games = pd.read_csv( DATA_DIR / "games_with_team_stats.csv",low_memory=False,)
    games["gameDateTimeEst"] = pd.to_datetime(games["gameDateTimeEst"])
    games["gameDate"] = pd.to_datetime( games["gameDate"]).dt.normalize()
    home_columns = {
        "gameId": "gameId",
        "gameDateTimeEst": "gameDateTimeEst",
        "gameDate": "gameDate",
        "hometeamId": "teamId",
    }
    away_columns = {
        "gameId": "gameId",
        "gameDateTimeEst": "gameDateTimeEst",
        "gameDate": "gameDate",
        "awayteamId": "teamId",
    }

    for stat in STATS:
        home_columns[f"home_{stat}"] = stat
        away_columns[f"away_{stat}"] = stat

    home = games[list(home_columns)].rename( columns=home_columns)
    home["isHome"] = 1

    away = games[list(away_columns)].rename(columns=away_columns)
    away["isHome"] = 0

    team_games = pd.concat([home, away], ignore_index=True,)
    team_games["teamId"] = team_games["teamId"].astype(str)

    team_games = team_games.sort_values(
        ["teamId", "gameDateTimeEst"]
    ).reset_index(drop=True)

    return games, team_games


def get_team_options(games):

    home = games[
        [
            "hometeamId",
            "hometeamCity",
            "hometeamName",
            "gameDateTimeEst",
        ]
    ].rename(
        columns={
            "hometeamId": "teamId",
            "hometeamCity": "city",
            "hometeamName": "name",
        }
    )

    away = games[
        [
            "awayteamId",
            "awayteamCity",
            "awayteamName",
            "gameDateTimeEst",
        ]
    ].rename(
        columns={
            "awayteamId": "teamId",
            "awayteamCity": "city",
            "awayteamName": "name",
        }
    )

    teams = pd.concat([home, away], ignore_index=True)
    teams["teamId"] = teams["teamId"].astype(str)

    teams = (
        teams.sort_values("gameDateTimeEst")
        .drop_duplicates("teamId", keep="last")
    )

    teams["label"] = teams["city"] + " " + teams["name"]

    return (
        teams.sort_values("label")
        .set_index("teamId")["label"]
        .to_dict()
    )


def get_team_features(team_games,team_id,prediction_date,):
    team_id = str(team_id)
    history = team_games[
        (team_games["teamId"] == team_id)
        & (team_games["gameDate"] < prediction_date)
    ].sort_values("gameDateTimeEst")

    features = {}
    for window in [5, 10]:
        recent = history.tail(window)
        for stat in ROLLING_STATS:
            values = recent[stat].dropna()
            if len(values) == 0:
                average = np.nan
            else:
                average = values.mean()
            feature_name = f"last{window}_{stat}"
            if stat == "win":
                feature_name += "Pct"
            elif stat == "teamScore":
                feature_name = f"last{window}_pointsFor"
            elif stat == "opponentScore":
                feature_name = f"last{window}_pointsAgainst"

            features[feature_name] = average

    season = (
        prediction_date.year + 1
        if prediction_date.month >= 10
        else prediction_date.year
    )

    season_history = history[
        history["gameDate"].apply(
            lambda date: date.year + 1
            if date.month >= 10
            else date.year
        ) == season
    ]

    for stat in ROLLING_STATS:
        values = season_history[stat].dropna()

        if len(values) == 0:
            average = np.nan
        else:
            average = values.mean()

        feature_name = f"season_{stat}"

        if stat == "win":
            feature_name = "season_winPct"
        elif stat == "teamScore":
            feature_name = "season_pointsFor"

        elif stat == "opponentScore":
            feature_name = "season_pointsAgainst"

        features[feature_name] = average

    if history.empty:
        features["restDays"] = np.nan
    else:
        last_game = history.iloc[-1]["gameDateTimeEst"]
        prediction_time = prediction_date + pd.Timedelta(hours=19)

        features["restDays"] = (
            prediction_time - last_game
        ).total_seconds() / (60 * 60 * 24)

    return features


def build_matchup_features( team_games, home_team_id,away_team_id,prediction_date, feature_columns,):

    prediction_date = pd.Timestamp(prediction_date).normalize()

    home_features = get_team_features(
        team_games,
        home_team_id,
        prediction_date,
    )

    away_features = get_team_features(
        team_games,
        away_team_id,
        prediction_date,
    )

    matchup = {}
    for name, value in home_features.items():
        matchup[f"home_{name}"] = value
    for name, value in away_features.items():
        matchup[f"away_{name}"] = value
    for name in home_features:
        matchup[f"diff_{name}"] = (
            home_features[name] - away_features[name]
        )

    return pd.DataFrame(
        [[matchup.get(column, np.nan) for column in feature_columns]],
        columns=feature_columns,
    )


def predict_matchup( model, imputer, scaler,features,):

    imputed = imputer.transform(features)
    scaled = scaler.transform(imputed)

    tensor = torch.tensor(
        scaled,
        dtype=torch.float32,
        device=DEVICE,
    )

    with torch.no_grad():
        logit = model(tensor)
        home_probability = torch.sigmoid(logit).item()

    return {
        "home_probability": home_probability,
        "away_probability": 1 - home_probability,
        "predicted_winner": (
            "home" if home_probability >= 0.5 else "away"
        ),
    }
