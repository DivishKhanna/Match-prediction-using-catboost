from __future__ import annotations

import sqlite3
from pathlib import Path
from collections import defaultdict, deque
from typing import Deque, Dict, List, Tuple

import pandas as pd

RESULT_MAP = {"win": 1, "draw": 0, "lose": -1}
FORM_WINDOW_DEFAULT = 5
H2H_WINDOW_DEFAULT = 5


def _mean_or_default(values: Deque[float], default: float) -> float:
    if not values:
        return default
    return float(sum(values) / len(values))


def _points_from_result(result: str) -> int:
    if result == "win":
        return 3
    if result == "draw":
        return 1
    return 0


def _invert_result(result: str) -> str:
    if result == "win":
        return "lose"
    if result == "lose":
        return "win"
    return "draw"


def load_matches(db_path: Path) -> pd.DataFrame:
    conn = sqlite3.connect(str(db_path))
    query = """
        SELECT match_api_id, date, home_team_api_id, away_team_api_id,
               home_team_goal, away_team_goal
        FROM Match
        WHERE home_team_api_id IS NOT NULL
          AND away_team_api_id IS NOT NULL
          AND home_team_goal IS NOT NULL
          AND away_team_goal IS NOT NULL
          AND date IS NOT NULL;
    """
    df = pd.read_sql(query, conn)
    conn.close()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "home_team_api_id", "away_team_api_id"])
    df = df.sort_values("date").reset_index(drop=True)

    df["goal_difference"] = df["home_team_goal"] - df["away_team_goal"]
    df["match_result"] = df["goal_difference"].apply(
        lambda gd: "win" if gd > 0 else ("draw" if gd == 0 else "lose")
    )
    return df


def compute_pi_ratings(
    matches: pd.DataFrame,
    initial_rating: float = 1500.0,
    k_factor: float = 40.0,
) -> Tuple[pd.DataFrame, Dict[int, float]]:
    ratings: Dict[int, float] = {}
    home_pre = []
    away_pre = []

    for _, row in matches.iterrows():
        home_team = int(row["home_team_api_id"])
        away_team = int(row["away_team_api_id"])
        result = row["match_result"]

        home_rating = ratings.get(home_team, initial_rating)
        away_rating = ratings.get(away_team, initial_rating)

        home_pre.append(home_rating)
        away_pre.append(away_rating)

        expected_home = 1 / (1 + 10 ** ((away_rating - home_rating) / 400))
        expected_away = 1 - expected_home

        if result == "win":
            actual_home = 1.0
        elif result == "draw":
            actual_home = 0.5
        else:
            actual_home = 0.0
        actual_away = 1 - actual_home

        ratings[home_team] = home_rating + k_factor * (actual_home - expected_home)
        ratings[away_team] = away_rating + k_factor * (actual_away - expected_away)

    enriched = matches.copy()
    enriched["home_team_pi_rating"] = home_pre
    enriched["away_team_pi_rating"] = away_pre
    return enriched, ratings


def add_form_features(
    matches: pd.DataFrame,
    form_window: int = FORM_WINDOW_DEFAULT,
    h2h_window: int = H2H_WINDOW_DEFAULT,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    team_points: Dict[int, Deque[int]] = defaultdict(lambda: deque(maxlen=form_window))
    team_gd: Dict[int, Deque[int]] = defaultdict(lambda: deque(maxlen=form_window))
    h2h_results: Dict[Tuple[int, int], Deque[int]] = defaultdict(lambda: deque(maxlen=h2h_window))

    home_form_points = []
    away_form_points = []
    home_goal_diff_avg = []
    away_goal_diff_avg = []
    h2h_home_points = []
    h2h_away_points = []

    for _, row in matches.iterrows():
        home_id = int(row["home_team_api_id"])
        away_id = int(row["away_team_api_id"])
        result = row["match_result"]
        goal_diff = int(row["goal_difference"])

        home_points_avg = _mean_or_default(team_points[home_id], 1.0)
        away_points_avg = _mean_or_default(team_points[away_id], 1.0)
        home_gd_avg = _mean_or_default(team_gd[home_id], 0.0)
        away_gd_avg = _mean_or_default(team_gd[away_id], 0.0)

        h2h_key = (home_id, away_id)
        h2h_list = h2h_results[h2h_key]
        if h2h_list:
            home_h2h_points = sum(3 if r > 0 else (1 if r == 0 else 0) for r in h2h_list) / len(h2h_list)
            away_h2h_points = sum(3 if r < 0 else (1 if r == 0 else 0) for r in h2h_list) / len(h2h_list)
        else:
            home_h2h_points = 1.0
            away_h2h_points = 1.0

        home_form_points.append(home_points_avg)
        away_form_points.append(away_points_avg)
        home_goal_diff_avg.append(home_gd_avg)
        away_goal_diff_avg.append(away_gd_avg)
        h2h_home_points.append(home_h2h_points)
        h2h_away_points.append(away_h2h_points)

        team_points[home_id].append(_points_from_result(result))
        team_points[away_id].append(_points_from_result(_invert_result(result)))
        team_gd[home_id].append(goal_diff)
        team_gd[away_id].append(-goal_diff)

        if result == "win":
            h2h_results[h2h_key].append(1)
        elif result == "draw":
            h2h_results[h2h_key].append(0)
        else:
            h2h_results[h2h_key].append(-1)

    enriched = matches.copy()
    enriched["home_form_points_avg"] = home_form_points
    enriched["away_form_points_avg"] = away_form_points
    enriched["home_goal_diff_avg"] = home_goal_diff_avg
    enriched["away_goal_diff_avg"] = away_goal_diff_avg
    enriched["h2h_home_points_avg"] = h2h_home_points
    enriched["h2h_away_points_avg"] = h2h_away_points

    state = {
        "team_points": team_points,
        "team_gd": team_gd,
        "h2h_results": h2h_results,
        "form_window": form_window,
        "h2h_window": h2h_window,
    }
    return enriched, state


def get_current_features(
    home_id: int,
    away_id: int,
    ratings: Dict[int, float],
    state: Dict[str, object],
    initial_rating: float,
) -> List[float]:
    team_points: Dict[int, Deque[int]] = state["team_points"]  # type: ignore[assignment]
    team_gd: Dict[int, Deque[int]] = state["team_gd"]  # type: ignore[assignment]
    h2h_results: Dict[Tuple[int, int], Deque[int]] = state["h2h_results"]  # type: ignore[assignment]

    home_points_avg = _mean_or_default(team_points[home_id], 1.0)
    away_points_avg = _mean_or_default(team_points[away_id], 1.0)
    home_gd_avg = _mean_or_default(team_gd[home_id], 0.0)
    away_gd_avg = _mean_or_default(team_gd[away_id], 0.0)

    h2h_key = (home_id, away_id)
    h2h_list = h2h_results[h2h_key]
    if h2h_list:
        home_h2h_points = sum(3 if r > 0 else (1 if r == 0 else 0) for r in h2h_list) / len(h2h_list)
        away_h2h_points = sum(3 if r < 0 else (1 if r == 0 else 0) for r in h2h_list) / len(h2h_list)
    else:
        home_h2h_points = 1.0
        away_h2h_points = 1.0

    home_rating = ratings.get(home_id, initial_rating)
    away_rating = ratings.get(away_id, initial_rating)

    pi_rating_diff = home_rating - away_rating
    form_points_diff = home_points_avg - away_points_avg
    goal_diff_trend_diff = home_gd_avg - away_gd_avg
    h2h_points_diff = home_h2h_points - away_h2h_points

    return [
        home_rating,
        away_rating,
        home_points_avg,
        away_points_avg,
        home_gd_avg,
        away_gd_avg,
        home_h2h_points,
        away_h2h_points,
        pi_rating_diff,
        form_points_diff,
        goal_diff_trend_diff,
        h2h_points_diff,
        1.0,
    ]


def build_training_frame(
    db_path: Path,
    initial_rating: float = 1500.0,
    k_factor: float = 40.0,
    max_matches: int | None = None,
) -> Tuple[pd.DataFrame, pd.Series, Dict[int, float], pd.DataFrame, Dict[str, object], List[str]]:
    matches = load_matches(db_path)
    if max_matches is not None:
        matches = matches.tail(max_matches).reset_index(drop=True)

    matches, ratings = compute_pi_ratings(
        matches,
        initial_rating=initial_rating,
        k_factor=k_factor,
    )

    matches, state = add_form_features(matches)

    matches["pi_rating_diff"] = matches["home_team_pi_rating"] - matches["away_team_pi_rating"]
    matches["form_points_diff"] = matches["home_form_points_avg"] - matches["away_form_points_avg"]
    matches["goal_diff_trend_diff"] = matches["home_goal_diff_avg"] - matches["away_goal_diff_avg"]
    matches["h2h_points_diff"] = matches["h2h_home_points_avg"] - matches["h2h_away_points_avg"]
    matches["home_advantage"] = 1.0

    matches = matches.dropna(
        subset=[
            "home_team_pi_rating",
            "away_team_pi_rating",
            "match_result",
            "home_form_points_avg",
            "away_form_points_avg",
            "home_goal_diff_avg",
            "away_goal_diff_avg",
            "h2h_home_points_avg",
            "h2h_away_points_avg",
            "pi_rating_diff",
            "form_points_diff",
            "goal_diff_trend_diff",
            "h2h_points_diff",
            "home_advantage",
        ]
    )
    feature_cols = [
        "home_team_pi_rating",
        "away_team_pi_rating",
        "home_form_points_avg",
        "away_form_points_avg",
        "home_goal_diff_avg",
        "away_goal_diff_avg",
        "h2h_home_points_avg",
        "h2h_away_points_avg",
        "pi_rating_diff",
        "form_points_diff",
        "goal_diff_trend_diff",
        "h2h_points_diff",
        "home_advantage",
    ]
    X = matches[feature_cols]
    y = matches["match_result"].map(RESULT_MAP)
    return X, y, ratings, matches, state, feature_cols


def load_teams(db_path: Path) -> pd.DataFrame:
    conn = sqlite3.connect(str(db_path))
    teams = pd.read_sql(
        "SELECT team_api_id, team_long_name, team_short_name FROM Team;",
        conn,
    )
    conn.close()
    return teams


def resolve_team_id(name: str, teams: pd.DataFrame) -> int:
    needle = name.strip().lower()
    if not needle:
        raise ValueError("Team name cannot be empty.")

    exact = teams[
        (teams["team_long_name"].str.lower() == needle)
        | (teams["team_short_name"].str.lower() == needle)
    ]
    if len(exact) == 1:
        return int(exact.iloc[0]["team_api_id"])

    contains = teams[
        teams["team_long_name"].str.lower().str.contains(needle, na=False)
    ]
    if len(contains) == 1:
        return int(contains.iloc[0]["team_api_id"])

    if len(exact) > 1:
        options = exact[["team_long_name", "team_short_name"]].drop_duplicates()
    else:
        options = contains[["team_long_name", "team_short_name"]].drop_duplicates()

    if options.empty:
        raise ValueError(f"No team found matching: {name}")

    preview = ", ".join(
        f"{row.team_long_name} ({row.team_short_name})"
        for row in options.itertuples(index=False)
    )
    raise ValueError(f"Multiple matches for '{name}': {preview}")


def get_team_name(team_id: int, teams: pd.DataFrame) -> str:
    row = teams[teams["team_api_id"] == team_id]
    if row.empty:
        return str(team_id)
    return str(row.iloc[0]["team_long_name"])
