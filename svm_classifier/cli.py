from __future__ import annotations
import argparse
import csv
import json
from .model import LinearSVM


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a linear SVM on a numeric CSV dataset")
    parser.add_argument("--data", default="examples/points.csv")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    args = parser.parse_args()
    with open(args.data, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    X = [[float(row["x1"]), float(row["x2"])] for row in rows]
    y = [row["label"] for row in rows]
    model = LinearSVM(args.epochs, args.learning_rate).fit(X, y)
    print(json.dumps({"rows": len(X), "epochs": args.epochs, "accuracy": model.score(X, y), "classes": model.classes_, "final_loss": model.loss_history_[-1]}, indent=2))


if __name__ == "__main__":
    main()
