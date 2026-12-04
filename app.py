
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

    /* Main background */
    .stApp {
        background:
            radial-gradient(
                ellipse at 50% -15%,
                rgba(124, 58, 237, 0.18),
                transparent 50%
            ),
            #0B1020;
        color: #F1F5F9;
    }

    .block-container {
        max-width: 1100px;
        padding-top: 3rem;
        padding-bottom: 4rem;
    }

    /* General typography */
    h1, h2, h3, p, label {
        color: #F1F5F9;
    }

    /* Hero header */
    .hero {
        text-align: center;
        padding: 1rem 0 2rem 0;
    }

    .hero-tag {
        display: inline-block;
        color: #C4B5FD;
        background: rgba(139, 92, 246, 0.12);
        border: 1px solid rgba(139, 92, 246, 0.3);
        border-radius: 30px;
        padding: 0.35rem 0.9rem;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 2px;
        margin-bottom: 1rem;
    }

    .main-title {
        font-size: 2.8rem;
        font-weight: 850;
        letter-spacing: 1px;
        color: #FFFFFF;
        margin: 0;
    }

    .title-accent {
        color: #A78BFA;
        text-shadow: 0 0 25px rgba(139, 92, 246, 0.5);
    }

    .subtitle {
        color: #94A3B8;
        font-size: 1rem;
        margin-top: 0.6rem;
    }

    /* Section headings */
    .section-heading {
        font-size: 1.15rem;
        font-weight: 750;
        color: #F1F5F9;
        margin: 1.2rem 0 0.8rem 0;
    }

    .section-description {
        color: #94A3B8;
        font-size: 0.9rem;
        margin-bottom: 1.2rem;
    }

    /* Team selector containers */
    div[data-baseweb="select"] > div {
        background-color: #171B35;
        border: 1px solid #343957;
        border-radius: 10px;
        color: #F8FAFC;
    }

    div[data-baseweb="select"] > div:hover {
        border-color: #8B5CF6;
    }

    div[data-baseweb="select"] * {
        color: #F8FAFC;
    }

    /* Date picker */
    div[data-testid="stDateInput"] input {
        background-color: #171B35;
        border: 1px solid #343957;
        border-radius: 10px;
        color: #F8FAFC;
    }

    div[data-testid="stDateInput"] input:focus {
        border-color: #8B5CF6;
        box-shadow: 0 0 0 1px #8B5CF6;
    }

    /* VS divider */
    .vs-container {
        display: flex;
        justify-content: center;
        align-items: center;
        height: 100%;
        padding-top: 2rem;
    }

    .vs-badge {
        background: rgba(139, 92, 246, 0.15);
        border: 1px solid rgba(139, 92, 246, 0.35);
        border-radius: 50%;
        width: 42px;
        height: 42px;
        display: flex;
        justify-content: center;
        align-items: center;
        color: #C4B5FD;
        font-weight: 800;
        font-size: 0.8rem;
    }

    /* Predict button */
    div.stButton > button {
        background: linear-gradient(
            110deg,
            #7C3AED,
            #8B5CF6,
            #A78BFA
        );
        color: white;
        border: 1px solid rgba(196, 181, 253, 0.3);
        border-radius: 10px;
        padding: 0.7rem 1.5rem;
        font-size: 1rem;
        font-weight: 750;
        width: 100%;
        transition: all 0.2s ease;
        box-shadow: 0 0 15px rgba(139, 92, 246, 0.2);
    }

    div.stButton > button:hover {
        border-color: #C4B5FD;
        color: white;
        transform: translateY(-2px);
        box-shadow:
            0 0 12px rgba(139, 92, 246, 0.5),
            0 0 30px rgba(139, 92, 246, 0.25);
    }

    div.stButton > button:focus {
        color: white;
        border-color: #C4B5FD;
    }

    /* Winner banner */
    .winner-banner {
        background:
            linear-gradient(
                110deg,
                rgba(124, 58, 237, 0.2),
                rgba(139, 92, 246, 0.06)
            );
        border: 1px solid rgba(167, 139, 250, 0.4);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        margin: 1rem 0 1.5rem 0;
        box-shadow: 0 0 25px rgba(139, 92, 246, 0.12);
    }

    .winner-label {
        color: #C4B5FD;
        font-size: 0.75rem;
        font-weight: 750;
        letter-spacing: 2px;
        margin-bottom: 0.5rem;
    }

    .winner-name {
        color: #FFFFFF;
        font-size: 1.8rem;
        font-weight: 850;
        text-shadow: 0 0 18px rgba(167, 139, 250, 0.35);
    }

    /* Probability cards */
    .prediction-card {
        background: linear-gradient(
            145deg,
            #1A2040,
            #141A30
        );
        padding: 1.5rem;
        border-radius: 15px;
        border: 1px solid #343957;
        text-align: center;
        min-height: 155px;
    }

    .home-card {
        border-top: 3px solid #8B5CF6;
        box-shadow: 0 0 20px rgba(139, 92, 246, 0.1);
    }

    .away-card {
        border-top: 3px solid #A78BFA;
    }

    .team-name {
        color: #CBD5E1;
        font-size: 1rem;
        font-weight: 650;
        margin-bottom: 0.5rem;
    }

    .probability {
        font-size: 2.5rem;
        font-weight: 850;
        color: #FFFFFF;
        letter-spacing: -1px;
    }

    .home-probability {
        color: #C4B5FD;
    }

    .away-probability {
        color: #A5B4FC;
    }

    .probability-label {
        color: #94A3B8;
        font-size: 0.8rem;
        margin-top: 0.3rem;
    }

    /* Comparison bar */
    .comparison-title {
        color: #CBD5E1;
        font-size: 0.85rem;
        font-weight: 700;
        margin: 1.5rem 0 0.7rem 0;
    }

    .comparison-bar {
        display: flex;
        width: 100%;
        height: 13px;
        background: #303650;
        border-radius: 20px;
        overflow: hidden;
    }

    .home-bar {
        background: linear-gradient(90deg, #7C3AED, #A78BFA);
        height: 100%;
    }

    .away-bar {
        background: linear-gradient(90deg, #818CF8, #6366F1);
        height: 100%;
    }

    .comparison-labels {
        display: flex;
        justify-content: space-between;
        color: #94A3B8;
        font-size: 0.8rem;
        margin-top: 0.5rem;
    }

    /* Empty state */
    .empty-state {
        background: rgba(23, 27, 53, 0.65);
        border: 1px dashed #414568;
        border-radius: 14px;
        padding: 2rem;
        text-align: center;
        margin-top: 1.5rem;
    }

    .empty-icon {
        font-size: 2rem;
        margin-bottom: 0.5rem;
    }

    .empty-title {
        color: #E2E8F0;
        font-weight: 700;
        font-size: 1rem;
    }

    .empty-text {
        color: #94A3B8;
        font-size: 0.85rem;
        margin-top: 0.4rem;
    }

    /* Footer note */
    .footnote {
        color: #64748B;
        font-size: 0.78rem;
        text-align: center;
        margin-top: 1.5rem;
    }

    /* Divider */
    hr {
        border-color: #29304A;
    }

    .model-stats {
        display: flex;
        justify-content: center;
        align-items: center;
        gap: 2.5rem;
        margin-top: 1.8rem;
        }

    .stat {
        text-align: center;
    }

    .stat-value {
        color: #C4B5FD;
        font-size: 1.5rem;
        font-weight: 850;
        text-shadow: 0 0 15px rgba(139, 92, 246, 0.35);
    }

    .stat-label {
        color: #94A3B8;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 1.2px;
        margin-top: 0.25rem;
    }

    .stat-divider {
        width: 1px;
        height: 35px;
        background: #343957;
    }

    </style>
    """,
    unsafe_allow_html=True,
)



st.markdown(
    """
<div class="hero">
    <div class="hero-tag">
        NEURAL NETWORK • WIN PROBABILITY ESTIMATION
    </div>
    <div class="main-title">
        NBA GAME <span class="title-accent">PREDICTOR</span>
    </div>
    <div class="subtitle">
        Neural network trained on historical NBA team statistics
    </div>
    <div class="model-stats">
        <div class="stat">
            <div class="stat-value">65.1%</div>
            <div class="stat-label">TEST ACCURACY</div>
        </div>
        <div class="stat-divider"></div>
        <div class="stat">
            <div class="stat-value">0.708</div>
            <div class="stat-label">ROC-AUC</div>
        </div>
        <div class="stat-divider"></div>
        <div class="stat">
            <div class="stat-value">0.714</div>
            <div class="stat-label">F1 SCORE</div>
        </div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

st.divider()




st.markdown(
    '<div class="section-heading">Select Your Matchup</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-description">'
    'Choose the teams and date to see what the model predicts.'
    '</div>',
    unsafe_allow_html=True,
)

team_ids = list(team_options.keys())
col1, vs_col, col2 = st.columns([5, 1, 5])
with col1:
    home_id = st.selectbox(
        "HOME TEAM",
        options=team_ids,
        format_func=lambda team_id: team_options[team_id],
        index=team_ids.index("1610612738")
        if "1610612738" in team_ids else 0,
    )

with vs_col:
    st.markdown(
        '<div class="vs-container"><div class="vs-badge">VS</div></div>',
        unsafe_allow_html=True,
    )

with col2:
    away_id = st.selectbox(
        "AWAY TEAM",
        options=team_ids,
        format_func=lambda team_id: team_options[team_id],
        index=team_ids.index("1610612742")
        if "1610612742" in team_ids else 1,
    )


st.write("")

date_col, button_col = st.columns([1, 1])

with date_col:
    game_date = st.date_input(
        "GAME DATE",
        value=date.today(),
        min_value=date(2000, 10, 1),
    )

with button_col:
    st.markdown(
        '<div style="height: 28px;"></div>',
        unsafe_allow_html=True,
    )

    predict_button = st.button(
        "✦  Predict Game",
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

            prediction = predict_matchup(
                model,
                imputer,
                scaler,
                features,
            )

            home_probability = prediction["home_probability"]
            away_probability = prediction["away_probability"]
            predicted_winner = prediction["predicted_winner"]
        home_name = team_options[home_id]
        away_name = team_options[away_id]

        winner_name = ( home_name if predicted_winner == "home" else away_name)
        st.divider()
        st.markdown(
            '<div class="section-heading">Prediction Results</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="winner-banner">
                <div class="winner-label">PREDICTED WINNER</div>
                <div class="winner-name">{winner_name}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        result_col1, result_col2 = st.columns(2)
        with result_col1:
            st.markdown(
                f"""
                <div class="prediction-card home-card">
                    <div class="team-name">{home_name}</div>
                    <div class="probability home-probability">
                        {home_probability:.2%}
                    </div>
                    <div class="probability-label">
                        Home Win Probability
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with result_col2:
            st.markdown(
                f"""
                <div class="prediction-card away-card">
                    <div class="team-name">{away_name}</div>
                    <div class="probability away-probability">
                        {away_probability:.2%}
                    </div>
                    <div class="probability-label">
                        Away Win Probability
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            f"""
            <div class="comparison-title">
                WIN PROBABILITY COMPARISON
            </div>

            <div class="comparison-bar">
                <div class="home-bar"
                     style="width: {home_probability * 100:.2f}%;">
                </div>
                <div class="away-bar"
                     style="width: {away_probability * 100:.2f}%;">
                </div>
            </div>

            <div class="comparison-labels">
                <span>{home_name} · {home_probability:.1%}</span>
                <span>{away_probability:.1%} · {away_name}</span>
            </div>

            """,
            unsafe_allow_html=True,
        )


else:
    st.markdown(
        """
        <div class="empty-state">
            <div class="empty-icon">🏀</div>
            <div class="empty-title">
                Ready to predict?
            </div>
            <div class="empty-text">
                Select two teams and a game date, then run your prediction.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
