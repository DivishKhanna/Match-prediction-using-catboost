from __future__ import annotations

import argparse
import json
from pathlib import Path

from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from utils import build_training_frame


def train_model(
    db_path: Path,
    model_path: Path,
    ratings_path: Path,
    initial_rating: float = 1500.0,
    k_factor: float = 40.0,
    max_matches: int | None = None,
    iterations: int = 600,
    learning_rate: float = 0.05,
    depth: int = 6,
    random_seed: int = 42,
) -> None:
    X, y, ratings, matches, _, feature_cols = build_training_frame(
        db_path=db_path,
        initial_rating=initial_rating,
        k_factor=k_factor,
        max_matches=max_matches,
    )

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=random_seed, stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=random_seed
        )

    model = CatBoostClassifier(
        iterations=iterations,
        learning_rate=learning_rate,
        depth=depth,
        random_seed=random_seed,
        loss_function="MultiClass",
        eval_metric="Accuracy",
        verbose=False,
    )
    model.fit(X_train, y_train, eval_set=(X_test, y_test))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    metadata = {
        "initial_rating": initial_rating,
        "k_factor": k_factor,
        "max_matches": max_matches,
        "iterations": iterations,
        "learning_rate": learning_rate,
        "depth": depth,
        "random_seed": random_seed,
        "trained_on_latest_date": str(matches["date"].max()),
        "feature_cols": feature_cols,
        "accuracy": accuracy,
        "ratings": {str(k): float(v) for k, v in ratings.items()},
    }
    ratings_path.parent.mkdir(parents=True, exist_ok=True)
    ratings_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Model saved: {model_path}")
    print(f"Ratings saved: {ratings_path}")
    print(f"Validation accuracy: {accuracy:.4f}")
    print("Classification report:")
    print(classification_report(y_test, y_pred))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CatBoost model using Pi ratings.")
    parser.add_argument("--db", required=True, type=Path, help="Path to database.sqlite")
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("artifacts/catboost_pi.cbm"),
        help="Path to save the trained model",
    )
    parser.add_argument(
        "--ratings-out",
        type=Path,
        default=Path("artifacts/pi_ratings.json"),
        help="Path to save ratings and metadata",
    )
    parser.add_argument("--initial-rating", type=float, default=1500.0)
    parser.add_argument("--k-factor", type=float, default=40.0)
    parser.add_argument("--max-matches", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_model(
        db_path=args.db,
        model_path=args.model_out,
        ratings_path=args.ratings_out,
        initial_rating=args.initial_rating,
        k_factor=args.k_factor,
        max_matches=args.max_matches,
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        random_seed=args.seed,
    )


if __name__ == "__main__":
    main()
