
import streamlit as st
import joblib
import pandas as pd

# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="MatchIQ | La Liga Predictor",
    layout="wide"
)


# =========================================
# CUSTOM STYLING
# =========================================

st.markdown("""
<style>

/* -----------------------------------------
   GLOBAL TYPOGRAPHY - iOS SYSTEM FONT
----------------------------------------- */

html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont,
                 "SF Pro Display", "SF Pro Text",
                 "Helvetica Neue", sans-serif !important;
}

.stApp {
    font-family: -apple-system, BlinkMacSystemFont,
                 "SF Pro Display", "SF Pro Text",
                 "Helvetica Neue", sans-serif;
}

h1, h2, h3, h4 {
    font-family: -apple-system, BlinkMacSystemFont,
                 "SF Pro Display", "Helvetica Neue", sans-serif !important;
    letter-spacing: -0.7px;
    font-weight: 650 !important;
}

h1 {
    letter-spacing: -1.5px;
    font-size: 2.7rem !important;
}

p, label, input, button, div {
    font-family: -apple-system, BlinkMacSystemFont,
                 "SF Pro Text", "Helvetica Neue", sans-serif;
}

/* -----------------------------------------
   PAGE LAYOUT
----------------------------------------- */

.block-container {
    max-width: 1100px;
    padding-top: 3rem;
    padding-bottom: 3rem;
}

.subtitle {
    color: #9299A3;
    font-size: 0.76rem;
    font-weight: 650;
    letter-spacing: 1.6px;
}

.description {
    color: #A1A1AA;
    font-size: 0.95rem;
    line-height: 1.6;
    margin-top: -5px;
}

/* -----------------------------------------
   MODERN PREDICTION BUTTON
----------------------------------------- */

div.stButton > button[kind="primary"] {
    background: #238B62 !important;
    color: #FFFFFF !important;
    border: 1px solid #238B62 !important;
    border-radius: 12px !important;

    height: 50px;
    padding: 0 24px;

    font-size: 0.95rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.2px;

    box-shadow: 0 3px 10px rgba(35, 139, 98, 0.16);

    transition: all 0.2s ease-in-out;
}

div.stButton > button[kind="primary"]:hover {
    background: #2BA775 !important;
    border-color: #2BA775 !important;
    box-shadow: 0 5px 16px rgba(35, 139, 98, 0.25);
    transform: translateY(-1px);
}

div.stButton > button[kind="primary"]:active {
    background: #19764F !important;
    transform: scale(0.985);
    box-shadow: none;
}

div.stButton > button[kind="primary"]:focus {
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(35, 139, 98, 0.22) !important;
}

/* -----------------------------------------
   SELECT BOXES
----------------------------------------- */

div[data-baseweb="select"] > div {
    border-radius: 10px;
    min-height: 46px;
    transition: border-color 0.2s ease;
}

div[data-baseweb="select"] > div:hover {
    border-color: #238B62;
}

/* -----------------------------------------
   PREDICTION RESULT CARD
----------------------------------------- */

.result-card {
    background: rgba(35, 139, 98, 0.10);
    border: 1px solid rgba(35, 139, 98, 0.25);
    border-radius: 14px;
    padding: 22px 24px;
    margin: 12px 0 24px 0;
}

.result-label {
    color: #9CCDB6;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1.2px;
}

.result-value {
    color: #E5F5EB;
    font-size: 1.8rem;
    font-weight: 700;
    letter-spacing: -0.8px;
    margin-top: 5px;
}

/* -----------------------------------------
   METRIC CARDS
----------------------------------------- */

div[data-testid="stMetric"] {
    background: rgba(128, 128, 128, 0.055);
    border: 1px solid rgba(128, 128, 128, 0.10);
    border-radius: 12px;
    padding: 18px;
}

div[data-testid="stMetricLabel"] {
    font-size: 0.85rem;
    color: #A1A1AA;
}

div[data-testid="stMetricValue"] {
    font-weight: 650;
    letter-spacing: -0.8px;
}

/* -----------------------------------------
   PROGRESS BARS
----------------------------------------- */

div[data-testid="stProgressBar"] > div {
    background: rgba(128, 128, 128, 0.16);
    border-radius: 20px;
}

div[data-testid="stProgressBar"] > div > div {
    background: #238B62;
    border-radius: 20px;
}

/* -----------------------------------------
   DATA TABLE
----------------------------------------- */

div[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}

/* -----------------------------------------
   EXPANDER
----------------------------------------- */

div[data-testid="stExpander"] {
    border-radius: 12px;
    border: 1px solid rgba(128, 128, 128, 0.15);
}

/* -----------------------------------------
   DIVIDERS AND SECTION NOTES
----------------------------------------- */

hr {
    border-color: rgba(128, 128, 128, 0.18);
    margin: 2rem 0;
}

.section-note {
    color: #9CA3AF;
    font-size: 0.85rem;
    margin-top: -10px;
}

/* -----------------------------------------
   FOOTER
----------------------------------------- */

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================
# LOAD MODEL
# =========================================

@st.cache_resource
def load_artifacts():
    return joblib.load("matchiq_model.pkl")



artifacts = load_artifacts()

model = artifacts["model"]
team_history = artifacts["team_history"]
features = artifacts["features"]

dataset_last_date = pd.to_datetime(
    artifacts["dataset_last_date"]
)

confusion_matrix_data = artifacts["confusion_matrix"]
confusion_labels = artifacts["confusion_labels"]



# =========================================
# TEAM FORM FUNCTIONS
# =========================================

def get_team_form(team_name):

    team_matches = team_history[
        team_history["Team"] == team_name
    ].sort_values(["Date", "MatchID"])

    recent_matches = team_matches.tail(5)

    return {
        "AvgGoalsFor_5": recent_matches["GoalsFor"].mean(),
        "AvgGoalsAgainst_5": recent_matches["GoalsAgainst"].mean(),
        "AvgPoints_5": recent_matches["Points"].mean()
    }


def build_match_features(home_team, away_team):

    home_form = get_team_form(home_team)
    away_form = get_team_form(away_team)

    match_input = pd.DataFrame([{
        "HomeTeam": home_team,
        "AwayTeam": away_team,
        "Home_AvgGoalsFor_5": home_form["AvgGoalsFor_5"],
        "Home_AvgGoalsAgainst_5": home_form["AvgGoalsAgainst_5"],
        "Home_AvgPoints_5": home_form["AvgPoints_5"],
        "Away_AvgGoalsFor_5": away_form["AvgGoalsFor_5"],
        "Away_AvgGoalsAgainst_5": away_form["AvgGoalsAgainst_5"],
        "Away_AvgPoints_5": away_form["AvgPoints_5"]
    }])

    return match_input[features], home_form, away_form


# =========================================
# HEADER
# =========================================

st.title("MatchIQ")

st.markdown(
    '<p class="subtitle">LA LIGA MATCH OUTCOME PREDICTION</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="description">Estimate football match outcomes '
    'using historical team performance and machine learning.</p>',
    unsafe_allow_html=True
)

st.caption(
    f"Dataset coverage: through {dataset_last_date.strftime('%B %d, %Y')}. "
    "This is a historical-data model, not a live match forecast."
)

st.divider()


# =========================================
# MATCH SETUP
# =========================================

st.subheader("Match Setup")

teams = sorted(team_history["Team"].unique())

col1, col2 = st.columns(2)

with col1:
    home_default = (
        teams.index("Barcelona")
        if "Barcelona" in teams else 0
    )

    home_team = st.selectbox(
        "Home Team",
        teams,
        index=home_default
    )

with col2:
    away_default = (
        teams.index("Real Madrid")
        if "Real Madrid" in teams else min(1, len(teams) - 1)
    )

    away_team = st.selectbox(
        "Away Team",
        teams,
        index=away_default
    )


predict_button = st.button(
    "Predict Match",
    type="primary",
    use_container_width=True
)


# =========================================
# PREDICTION
# =========================================

if predict_button:

    if home_team == away_team:
        st.error("Choose two different teams to generate a prediction.")

    else:
        match_input, home_form, away_form = build_match_features(
            home_team,
            away_team
        )

        prediction = model.predict(match_input)[0]
        probabilities = model.predict_proba(match_input)[0]

        probability_results = dict(
            zip(model.classes_, probabilities)
        )

        outcome_names = {
            "H": "Home Win",
            "D": "Draw",
            "A": "Away Win"
        }

        st.divider()

        st.subheader("Prediction Result")

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Predicted Outcome</div>
                <div class="result-value">
                    {outcome_names[prediction]}
                </div>
                <div style="color:#A7C7B5; margin-top:5px;">
                    {home_team} vs {away_team}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.subheader("Estimated Probabilities")

        probability_columns = st.columns(3)

        for column, outcome in zip(
            probability_columns, ["H", "D", "A"]
        ):

            probability = probability_results[outcome]

            with column:
                st.metric(
                    outcome_names[outcome],
                    f"{probability:.2%}"
                )

                st.progress(float(probability))

        st.divider()

        st.subheader("Recent Team Performance")

        st.caption(
            "Average statistics from each team's last five "
            "available matches in the dataset, which ends on "
            f"{dataset_last_date.strftime('%B %d, %Y')}."
        )

        comparison = pd.DataFrame({
            home_team: [
                home_form["AvgGoalsFor_5"],
                home_form["AvgGoalsAgainst_5"],
                home_form["AvgPoints_5"]
            ],
            away_team: [
                away_form["AvgGoalsFor_5"],
                away_form["AvgGoalsAgainst_5"],
                away_form["AvgPoints_5"]
            ]
        }, index=[
            "Average Goals Scored",
            "Average Goals Conceded",
            "Average Points"
        ])

        st.dataframe(
            comparison.style.format("{:.2f}"),
            use_container_width=True
        )


# =========================================
# MODEL PERFORMANCE
# =========================================

st.divider()

st.subheader("Model Performance")

st.caption(
    "Evaluation results from the held-out test dataset "
    "(2023/24 and 2024/25 seasons)."
)

# Overall metrics
metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric("Accuracy", "51.58%")
metric2.metric("Macro Precision", "44.38%")
metric3.metric("Macro Recall", "44.66%")
metric4.metric("Macro F1-Score", "40.38%")

st.markdown("### Performance by Outcome")

# Per-class evaluation results
class_results = pd.DataFrame({
    "Outcome": ["Home Win", "Draw", "Away Win"],
    "Precision": [0.53, 0.29, 0.50],
    "Recall": [0.85, 0.05, 0.45],
    "F1-Score": [0.66, 0.08, 0.47],
    "Test Samples": [336, 204, 220]
})

st.dataframe(
    class_results.style.format({
        "Precision": "{:.2f}",
        "Recall": "{:.2f}",
        "F1-Score": "{:.2f}"
    }),
    use_container_width=True,
    hide_index=True
)

# Interpretation
st.markdown("### What These Results Mean")

st.markdown("""
- **Home Win:** The model performs best at identifying home wins,
  with an 85% recall.
- **Draw:** The model struggles to identify draws, with only a
  5% recall.
- **Away Win:** The model has moderate performance, identifying
  45% of actual away wins.
""")

st.info(
    "The model favors home-win predictions and has difficulty "
    "recognizing draws. This is an important limitation to "
    "consider when interpreting its predictions."
)


# =========================================
# CONFUSION MATRIX
# =========================================

st.markdown("### Confusion Matrix")

st.caption(
    "Actual outcomes compared with the model's predicted outcomes."
)

outcome_names = {
    "H": "Home Win",
    "D": "Draw",
    "A": "Away Win"
}

confusion_df = pd.DataFrame(
    confusion_matrix_data,
    index=[
        f"Actual {outcome_names[label]}"
        for label in confusion_labels
    ],
    columns=[
        f"Predicted {outcome_names[label]}"
        for label in confusion_labels
    ]
)

st.dataframe(
    confusion_df.style.background_gradient(
        cmap="Greens",
        axis=None
    ).format("{:.0f}"),
    use_container_width=True
)

st.caption(
    "The diagonal cells represent correct predictions. "
    "Values outside the diagonal represent incorrect predictions."
)


# =========================================
# FOOTER
# =========================================

st.divider()

st.caption("MatchIQ | Machine Learning Football Analytics")

st.caption(
    "MatchIQ is an educational machine learning project. "
    "Predictions are estimates based on historical data, are not "
    "guaranteed outcomes, and do not account for live team news, "
    "injuries, lineups, or current-season performance."
)
