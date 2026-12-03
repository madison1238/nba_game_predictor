
import streamlit as st
import pandas as pd
from datetime import date

from src.prediction import (
    load_model,
    load_team_history,
    get_team_options,
    build_matchup_features,
    predict_matchup,
)


st.set_page_config(
    page_title="NBA Game Predictor",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="collapsed",
)



@st.cache_resource
def load_prediction_resources():
    model, imputer, scaler, feature_columns = load_model()
    team_history, team_games = load_team_history()

    team_options = get_team_options(team_history)

    return (
        model,
        imputer,
        scaler,
        feature_columns,
        team_games,
        team_options,
    )


(
    model,
    imputer,
    scaler,
    feature_columns,
    team_games,
    team_options,
) = load_prediction_resources()



st.markdown(
    """
    <style>
        .stApp {
            background-color: #101827;
            color: #F1F5F9;
        }

        h1, h2, h3 {
            color: #F8FAFC;
        }

        .main-title {
            font-size: 2.8rem;
            font-weight: 800;
            color: #F8FAFC;
            margin-bottom: 0;
        }

        .subtitle {
            color: #94A3B8;
            font-size: 1rem;
            margin-bottom: 2rem;
        }

        .prediction-card {
            background-color: #1E293B;
            padding: 1.5rem;
            border-radius: 14px;
            border: 1px solid #334155;
            text-align: center;
        }

        .team-name {
            color: #CBD5E1;
            font-size: 1rem;
        }

        .probability {
            font-size: 2.5rem;
            font-weight: 800;
            color: #F8FAFC;
        }

        .winner {
            color: #4ADE80;
            font-weight: 700;
            font-size: 1.4rem;
        }

        div.stButton > button {
            background-color: #22C55E;
            color: #0F172A;
            border: none;
            border-radius: 8px;
            padding: 0.65rem 1.5rem;
            font-weight: 700;
            width: 100%;
        }

        div.stButton > button:hover {
            background-color: #16A34A;
            color: white;
        }
    </style>
    """,
    unsafe_allow_html=True,
)



st.markdown(
    '<div class="main-title">🏀 NBA GAME PREDICTOR</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Neural network-powered NBA game predictions'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()




st.subheader("Select a Matchup")

team_ids = list(team_options.keys())

col1, col2 = st.columns(2)

with col1:
    home_id = st.selectbox(
        "Home Team",
        options=team_ids,
        format_func=lambda team_id: team_options[team_id],
        index=team_ids.index("1610612738")
        if "1610612738" in team_ids else 0,
    )

with col2:
    away_id = st.selectbox(
        "Away Team",
        options=team_ids,
        format_func=lambda team_id: team_options[team_id],
        index=team_ids.index("1610612742")
        if "1610612742" in team_ids else 1,
    )

date_col, button_col = st.columns([2, 1])

with date_col:
    game_date = st.date_input(
        "Game Date",
        value=date.today(),
        min_value=date(2000, 10, 1),
    )

with button_col:
    st.write("")
    st.write("")
    predict_button = st.button(
        "Predict Game",
        use_container_width=True,
    )




if predict_button:

    if home_id == away_id:
        st.error("Please select two different teams.")

    else:
        with st.spinner("Analyzing matchup..."):

            prediction_date = pd.Timestamp(game_date)

            features = build_matchup_features(
                team_games,
                home_id,
                away_id,
                prediction_date,
                feature_columns,
            )

            prediction = predict_matchup(model, imputer, scaler, features)
            home_probability = prediction["home_probability"]
            away_probability = prediction["away_probability"]
            predicted_winner = prediction["predicted_winner"]
                        

        st.divider()
        st.subheader("Prediction Results")

        home_name = team_options[home_id]
        away_name = team_options[away_id]

        if predicted_winner == "home":
            winner_name = home_name
        else:
            winner_name = away_name

        st.markdown(
            f'<div class="winner">Predicted Winner: {winner_name}</div>',
            unsafe_allow_html=True,
        )

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.markdown(
                f"""
                <div class="prediction-card">
                    <div class="team-name">{home_name}</div>
                    <div class="probability">{home_probability:.2%}</div>
                    <div>Home Win Probability</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with result_col2:
            st.markdown(
                f"""
                <div class="prediction-card">
                    <div class="team-name">{away_name}</div>
                    <div class="probability">{away_probability:.2%}</div>
                    <div>Away Win Probability</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")


else:
    st.info(
        "Select two teams and a game date, then click Predict Game "
        "to see the model's prediction."
    )
