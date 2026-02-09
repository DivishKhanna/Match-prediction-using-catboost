from __future__ import annotations

import argparse
from pathlib import Path

from catboost import CatBoostClassifier

from train import train_model
from utils import (
    build_training_frame,
    get_current_features,
    get_team_name,
    load_teams,
    resolve_team_id,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict match outcome for two teams.")
    parser.add_argument("--db", required=True, type=Path, help="Path to database.sqlite")
    parser.add_argument(
        "--home",
        required=True,
        help="Home team name (long or short name)",
    )
    parser.add_argument(
        "--away",
        required=True,
        help="Away team name (long or short name)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("artifacts/catboost_pi.cbm"),
        help="Path to trained model",
    )
    parser.add_argument(
        "--ratings",
        type=Path,
        default=Path("artifacts/pi_ratings.json"),
        help="Path to ratings metadata",
    )
    parser.add_argument("--initial-rating", type=float, default=1500.0)
    parser.add_argument("--k-factor", type=float, default=40.0)
    parser.add_argument("--max-matches", type=int, default=None)
    parser.add_argument(
        "--no-train-if-missing",
        action="store_false",
        dest="train_if_missing",
        help="Fail if model is missing instead of training",
    )
    parser.add_argument(
        "--no-proba",
        action="store_false",
        dest="show_proba",
        help="Hide class probabilities",
    )
    parser.set_defaults(train_if_missing=True, show_proba=True)
    return parser.parse_args()


def load_model(model_path: Path) -> CatBoostClassifier:
    model = CatBoostClassifier()
    model.load_model(str(model_path))
    return model


def main() -> None:
    args = parse_args()

    if not args.model.exists():
        if args.train_if_missing:
            train_model(
                db_path=args.db,
                model_path=args.model,
                ratings_path=args.ratings,
                initial_rating=args.initial_rating,
                k_factor=args.k_factor,
                max_matches=args.max_matches,
            )
        else:
            raise FileNotFoundError(f"Model not found: {args.model}")

    model = load_model(args.model)

    teams = load_teams(args.db)
    home_id = resolve_team_id(args.home, teams)
    away_id = resolve_team_id(args.away, teams)

    _, _, ratings, _, state, _ = build_training_frame(
        db_path=args.db,
        initial_rating=args.initial_rating,
        k_factor=args.k_factor,
        max_matches=args.max_matches,
    )

    features = get_current_features(
        home_id=home_id,
        away_id=away_id,
        ratings=ratings,
        state=state,
        initial_rating=args.initial_rating,
    )

    proba = model.predict_proba([features])[0]
    classes = list(model.classes_)
    prob_map = dict(zip(classes, proba))

    best_class = max(prob_map, key=prob_map.get)
    outcome = {
        1: "Home win",
        0: "Draw",
        -1: "Away win",
    }.get(best_class, str(best_class))

    home_name = get_team_name(home_id, teams)
    away_name = get_team_name(away_id, teams)

    print(f"Home: {home_name}")
    print(f"Away: {away_name}")
    print(f"Prediction: {outcome}")

    if args.show_proba:
        print("Probabilities:")
        print(f"  Home win: {prob_map.get(1, 0.0):.3f}")
        print(f"  Draw:     {prob_map.get(0, 0.0):.3f}")
        print(f"  Away win: {prob_map.get(-1, 0.0):.3f}")


if __name__ == "__main__":
    main()
