# MatchIQ — La Liga Match Outcome Predictor

A machine learning project that predicts the possible outcome of Spanish La Liga football matches using historical team performance.

## Overview

MatchIQ is a machine learning application designed to estimate the probability of a home win, draw, or away win in a La Liga match. It uses historical match data and team performance statistics to generate predictions through a trained classification model.

The project combines data preprocessing, feature engineering, model evaluation, and an interactive Streamlit web application.

## Features

- Predicts Home Win, Draw, or Away Win
- Displays probability estimates for all three outcomes
- Compares the recent performance of both teams
- Uses rolling statistics based on each team's last five matches
- Evaluates multiple machine learning models
- Displays model performance metrics and a confusion matrix
- Interactive web interface built with Streamlit

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit
- Google Colab

## Dataset

The dataset contains Spanish La Liga match records from the 2015/16 to 2024/25 seasons.

The data includes match information such as teams, goals, and match outcomes.

After preprocessing and removing matches without sufficient historical information for rolling features, the dataset contains approximately 3,780 matches.

### Target Variable

| Value | Outcome |
|---|---|
| H | Home Win |
| D | Draw |
| A | Away Win |

## Feature Engineering

Match predictions are based on team performance statistics calculated from their previous five matches.

Features include:

- Home Team
- Away Team
- Home Average Goals Scored
- Home Average Goals Conceded
- Home Average Points
- Away Average Goals Scored
- Away Average Goals Conceded
- Away Average Points

Historical statistics are shifted to ensure that the current match's result is not included in the features used for prediction.

## Machine Learning Models

The following models were evaluated:

- Dummy Classifier — baseline model
- Logistic Regression
- Random Forest Classifier

Logistic Regression was selected as the final model based on the evaluation and comparison conducted during the project.

## Model Evaluation

The model was evaluated using matches from the 2023/24 and 2024/25 seasons, which were separated from the training data chronologically.

| Metric | Score |
|---|---:|
| Accuracy | 51.58% |
| Macro Precision | 44.38% |
| Macro Recall | 44.66% |
| Macro F1-Score | 40.38% |

### Performance by Outcome

| Outcome | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Home Win | 0.53 | 0.85 | 0.66 |
| Draw | 0.29 | 0.05 | 0.08 |
| Away Win | 0.50 | 0.45 | 0.47 |

The model performs best at identifying home wins but struggles to recognize draws. This limitation is reflected in the evaluation metrics and confusion matrix.

## Application

MatchIQ provides an interactive interface where users can select two La Liga teams and generate a prediction.

The application displays:

- Predicted match outcome
- Estimated probability of each outcome
- Recent team performance comparison
- Model evaluation results
- Confusion matrix

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/mitochndr1a/MatchIQ.git
cd MatchIQ
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

## Project Structure

```text
MatchIQ/
├── app.py
├── matchiq_model.pkl
├── MatchIQ_LaLiga_Prediction.ipynb
├── requirements.txt
├── README.md
└── screenshots/
```

## Limitations

- The dataset ends with the 2024/25 season.
- Predictions are not live forecasts.
- The model does not account for player injuries, suspensions, starting lineups, transfers, or real-time team news.
- Draw prediction performance is particularly limited.
- Probability estimates are model outputs and should not be interpreted as guaranteed outcomes.

## Future Improvements

- Incorporate more match-specific features
- Include player availability and lineup information
- Explore additional machine learning models
- Improve draw prediction performance
- Integrate updated match data
- Deploy the application online

## Disclaimer

MatchIQ is an educational machine learning project. Its predictions are estimates based on historical data and are not guaranteed match outcomes.

---

**Developed as a personal machine learning portfolio project.**
