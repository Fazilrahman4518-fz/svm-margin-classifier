"""Linear support-vector machine trained with deterministic subgradient descent."""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class BinaryModel:
    weights: tuple[float, ...]
    bias: float


class LinearSVM:
    """One-vs-rest linear SVM using the L2 hinge-loss objective."""

    def __init__(self, epochs: int = 400, learning_rate: float = 0.03,
                 regularization: float = 0.01, seed: int = 7) -> None:
        if epochs < 1 or learning_rate <= 0 or regularization <= 0:
            raise ValueError("epochs must be positive and learning_rate/regularization must be positive")
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.seed = seed
        self.classes_: tuple[str, ...] = ()
        self.models_: dict[str, BinaryModel] = {}
        self.loss_history_: list[float] = []

    @staticmethod
    def _validate(X: Sequence[Sequence[float]], y: Sequence[str] | None = None) -> int:
        if not X or not X[0]:
            raise ValueError("X must be non-empty")
        width = len(X[0])
        if any(len(row) != width for row in X):
            raise ValueError("all rows must have the same number of features")
        if any(not math.isfinite(value) for row in X for value in row):
            raise ValueError("features must be finite numbers")
        if y is not None and (len(X) != len(y) or any(not isinstance(label, str) or not label for label in y)):
            raise ValueError("X and y must have matching rows and non-empty string labels")
        return width

    def _fit_binary(self, X: Sequence[Sequence[float]], y: Sequence[int], class_name: str) -> BinaryModel:
        weights = [0.0] * len(X[0])
        bias = 0.0
        for epoch in range(self.epochs):
            rate = self.learning_rate / (1.0 + 0.01 * epoch)
            total_loss = 0.0
            for row, target in zip(X, y):
                margin = target * (sum(w * value for w, value in zip(weights, row)) + bias)
                hinge = max(0.0, 1.0 - margin)
                total_loss += hinge + 0.5 * self.regularization * sum(w * w for w in weights)
                if hinge > 0:
                    for i, value in enumerate(row):
                        weights[i] = (1 - rate * self.regularization) * weights[i] + rate * target * value
                    bias += rate * target
                else:
                    weights = [(1 - rate * self.regularization) * w for w in weights]
            if epoch == self.epochs - 1 or epoch % max(1, self.epochs // 10) == 0:
                self.loss_history_.append(total_loss / len(X))
        return BinaryModel(tuple(weights), bias)

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[str]) -> "LinearSVM":
        width = self._validate(X, y)
        self.classes_ = tuple(sorted(set(y)))
        self.models_ = {}
        self.loss_history_ = []
        for class_name in self.classes_:
            targets = [1 if label == class_name else -1 for label in y]
            self.models_[class_name] = self._fit_binary(X, targets, class_name)
        if len(self.models_) < 2:
            raise ValueError("at least two classes are required")
        assert width == len(next(iter(self.models_.values())).weights)
        return self

    @staticmethod
    def _score(model: BinaryModel, row: Sequence[float]) -> float:
        return sum(w * value for w, value in zip(model.weights, row)) + model.bias

    def decision_function(self, X: Sequence[Sequence[float]]) -> list[dict[str, float]]:
        if not self.models_:
            raise ValueError("fit must be called before prediction")
        self._validate(X)
        return [{label: self._score(model, row) for label, model in self.models_.items()} for row in X]

    def predict(self, X: Sequence[Sequence[float]]) -> list[str]:
        return [max(scores, key=lambda label: (scores[label], label)) for scores in self.decision_function(X)]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[str]) -> float:
        predictions = self.predict(X)
        return sum(actual == predicted for actual, predicted in zip(y, predictions)) / len(y)
