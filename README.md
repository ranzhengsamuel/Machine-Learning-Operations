# Predict the Next NBA MVP

> **Looking for the main project?** It is in the [`model/`](./model) folder, **not** in `STT890 Homework 1.ipynb`.
> That notebook (and `MLOps Homework 1.pdf`, `Question 3/4.jpeg`, `sampregdata.csv`) is an earlier course assignment kept in this repo for reference.

**Live app:** https://predict-the-next-mvp-for-the-nba.streamlit.app/

A machine learning project that predicts who statistically should win the NBA regular-season MVP, and shows the top candidates with their MVP probabilities. It is a group project by **Ran Zheng (Samuel)** and **Harshitha J**. The original group repository is [Harshitha653-prog/Predict-the-next-MVP-for-the-NBA](https://github.com/Harshitha653-prog/Predict-the-next-MVP-for-the-NBA).

## Why this project

We watch a lot of NBA, and every year people argue about whether the MVP voting got it right. We wanted a data-driven answer: using player stats alone, who *should* be MVP? The model only targets the **regular-season** MVP (not playoffs or the NBA Cup).

## Repository layout

| Path | What it is |
|---|---|
| `model/` | **Main work.** Data cleaning, EDA, feature selection, model training and evaluation |
| `data/` | Datasets (historical Kaggle data and current-season data) |
| `API/` | Pulling current-season stats from the live source |
| `app.py` | Streamlit app (the live demo above) |
| `output/` | Model outputs and predictions |
| `requirements.txt` | Python dependencies |

## Approach

**Data.** NBA player-season data from Kaggle, 1982 to 2022 (about 18,000 rows, around 50 columns per row). Current-season stats come from an API so the app can update every day.

**Target.** `award_share`, the share of MVP votes a player received, instead of a plain 0/1 "is MVP" label. Predicting a continuous share tells us not just who wins, but how close other players are, and where the real MVP would rank if we miss.

**Cleaning.**
- Only players with enough games are candidates: 65+ games (the official rule since 2023, and true of every MVP since 1982). The shortened seasons (1998-99, 2011-12, 2019-20, 2020-21) use 80% of the games played that season. This leaves 8,598 rows.
- The only missing values are in `fg3_pct`. They occur because the player took zero 3-point attempts (checked in the data), so they are filled with 0.

**Feature selection.** About 50 columns is too many and heavily collinear (for example `fg_per_g` and `pts_per_g` correlate at 0.98). We narrowed down to a small set of basic stats (points, rebounds, assists, steals, blocks, minutes, games), efficiency and usage (`ts_pct`, `usg_pct`), and team performance (`win_loss_pct`). The advanced stats `per`, `ws` and `bpm` are not available in the current-season data, so they cannot be used for live prediction.

**Train/test split.** Not random. Every 5th season (1984, 1989, ..., 2019) is held out for testing, so the test set mixes older and newer eras of play. Models are tuned with season-grouped cross-validation (`GroupKFold`).

**Models compared.** Ridge, SVR (RBF kernel), Random Forest, XGBoost.

## Results

Held-out test seasons (8 seasons):

| Model | Test top-1 (correct MVP) | Mean rank of real MVP | Test R² |
|---|---|---|---|
| Ridge | 0.500 | 1.625 | 0.330 |
| SVR (RBF) | 0.625 | 1.500 | 0.736 |
| Random Forest | 0.625 | 1.500 | 0.743 |
| XGBoost | 0.500 | 1.625 | 0.746 |

XGBoost fits the training set almost perfectly (train top-1 = 1.0), a sign of overfitting. We chose **Random Forest** as the final model.

Leave-one-season-out check with Random Forest across all 41 seasons: **29 / 41 MVPs predicted correctly (71%)**, and the real MVP ranks 1.85 on average in the model's list. Errors cluster in the 1990s and 2000s; from 2011 onward only 2017 was missed.

The app also converts predicted vote share into **MVP probabilities** (a softmax over each season's candidates), so it can show a top-3 list per season. Example: for 2022 the model correctly ranks Nikola Jokić first.

## Pipeline

![Process diagram](Process_diagram.jpeg)

Define the question and data, check data quality, engineer features, build the target, split by season, train and compare models, decide whether to accept the model, then deploy it to a Streamlit app that is fed with the latest scores every day and monitored.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- Injured players have to be removed manually. Injuries are not modeled.
- Predictions are only about statistics. Real MVP voting also depends on narrative and voter preferences, which the model does not see.
- Accuracy is lower on older seasons, where playing styles and voting patterns differ from today.

## Authors

- Ran Zheng (Samuel), [@ranzhengsamuel](https://github.com/ranzhengsamuel)
- Harshitha J, [@Harshitha653-prog](https://github.com/Harshitha653-prog)
