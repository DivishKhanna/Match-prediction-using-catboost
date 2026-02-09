# Football Match Outcome Prediction (CatBoost + Pi Ratings)

This repo trains a CatBoost classifier using Pi ratings (Elo-style ratings) derived from historical match results. A user can enter two teams and get a predicted outcome.

**Data**
This project expects a SQLite database named database.sqlite from the  European Soccer Database dataset.
Download the dataset here and place database.sqlite in the repo root:

`
https://www.kaggle.com/datasets/hugomathien/soccer
`

**Quickstart**
1. python -m pip install -r requirements.txt
2. python scripts/train.py --db database.sqlite
3. python scripts/predict.py --db database.sqlite --home Arsenal --away Chelsea

**How It Works**
- Pi ratings are updated sequentially from match outcomes.
- For each match, the model uses **pre-match** features.
- Home/away Pi ratings.
- Recent form (points per match).
- Recent goal-difference trend.
- Head-to-head points averages.
- Feature differences (home minus away).
- Home advantage bias.
- CatBoost is trained to predict the outcome: home win, draw, or away win.

**Notes**
- database.sqlite is excluded from git by default.
- Training can take a few minutes depending on your machine.
- Model artifacts are saved to artifacts/.
