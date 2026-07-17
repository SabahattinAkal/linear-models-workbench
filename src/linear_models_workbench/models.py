"""Educational linear models implemented from first principles with NumPy."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _xy(features: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64).reshape(-1)
    if x.ndim != 2 or len(x) != len(y) or len(x) == 0:
        raise ValueError("features must be 2D and aligned with a non-empty target")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("training data contains non-finite values")
    return x, y


@dataclass
class LinearRegressor:
    ridge_alpha: float = 0.0
    fit_intercept: bool = True

    def fit(self, features: np.ndarray, target: np.ndarray) -> "LinearRegressor":
        x, y = _xy(features, target)
        design = np.column_stack([np.ones(len(x)), x]) if self.fit_intercept else x
        penalty = np.eye(design.shape[1]) * self.ridge_alpha
        if self.fit_intercept:
            penalty[0, 0] = 0.0
        parameters = np.linalg.pinv(design.T @ design + penalty) @ design.T @ y
        if self.fit_intercept:
            self.intercept_ = float(parameters[0])
            self.coef_ = parameters[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = parameters
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise RuntimeError("model must be fitted first")
        return np.asarray(features, dtype=float) @ self.coef_ + self.intercept_


@dataclass
class RegularizedRegressor:
    l1_alpha: float = 0.0
    l2_alpha: float = 0.0
    learning_rate: float = 0.04
    max_iter: int = 4000
    tolerance: float = 1e-8
    loss_curve_: list[float] = field(default_factory=list, init=False)

    def fit(self, features: np.ndarray, target: np.ndarray) -> "RegularizedRegressor":
        x, y = _xy(features, target)
        if self.l1_alpha < 0 or self.l2_alpha < 0:
            raise ValueError("regularization strengths must be non-negative")
        self.coef_ = np.zeros(x.shape[1], dtype=float)
        self.intercept_ = float(np.mean(y))
        self.loss_curve_ = []
        for iteration in range(self.max_iter):
            prediction = x @ self.coef_ + self.intercept_
            residual = prediction - y
            gradient = x.T @ residual / len(x) + self.l2_alpha * self.coef_
            candidate = self.coef_ - self.learning_rate * gradient
            shrinkage = self.learning_rate * self.l1_alpha
            candidate = np.sign(candidate) * np.maximum(np.abs(candidate) - shrinkage, 0.0)
            new_intercept = self.intercept_ - self.learning_rate * float(np.mean(residual))
            self.coef_, self.intercept_ = candidate, new_intercept
            if iteration % 10 == 0 or iteration == self.max_iter - 1:
                loss = (
                    0.5 * float(np.mean(np.square(x @ self.coef_ + self.intercept_ - y)))
                    + self.l1_alpha * float(np.sum(np.abs(self.coef_)))
                    + 0.5 * self.l2_alpha * float(np.sum(np.square(self.coef_)))
                )
                self.loss_curve_.append(loss)
                if len(self.loss_curve_) > 2 and abs(self.loss_curve_[-2] - loss) < self.tolerance:
                    break
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise RuntimeError("model must be fitted first")
        return np.asarray(features, dtype=float) @ self.coef_ + self.intercept_


@dataclass
class LogisticRegressionGD:
    l2_alpha: float = 0.01
    learning_rate: float = 0.08
    max_iter: int = 3000
    tolerance: float = 1e-8
    loss_curve_: list[float] = field(default_factory=list, init=False)

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        clipped = np.clip(values, -35, 35)
        return 1.0 / (1.0 + np.exp(-clipped))

    def fit(self, features: np.ndarray, target: np.ndarray) -> "LogisticRegressionGD":
        x, y = _xy(features, target)
        if not set(np.unique(y)).issubset({0.0, 1.0}):
            raise ValueError("logistic target must contain only 0 and 1")
        self.coef_ = np.zeros(x.shape[1], dtype=float)
        self.intercept_ = 0.0
        self.loss_curve_ = []
        for iteration in range(self.max_iter):
            probability = self._sigmoid(x @ self.coef_ + self.intercept_)
            error = probability - y
            self.coef_ -= self.learning_rate * (x.T @ error / len(x) + self.l2_alpha * self.coef_)
            self.intercept_ -= self.learning_rate * float(np.mean(error))
            if iteration % 10 == 0 or iteration == self.max_iter - 1:
                probability = np.clip(self._sigmoid(x @ self.coef_ + self.intercept_), 1e-12, 1 - 1e-12)
                loss = float(-np.mean(y * np.log(probability) + (1 - y) * np.log(1 - probability)))
                loss += 0.5 * self.l2_alpha * float(np.sum(np.square(self.coef_)))
                self.loss_curve_.append(loss)
                if len(self.loss_curve_) > 2 and abs(self.loss_curve_[-2] - loss) < self.tolerance:
                    break
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise RuntimeError("model must be fitted first")
        positive = self._sigmoid(np.asarray(features, dtype=float) @ self.coef_ + self.intercept_)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, features: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(features)[:, 1] >= threshold).astype(int)


def polynomial_design(values: np.ndarray, degree: int) -> np.ndarray:
    if degree < 1:
        raise ValueError("degree must be at least 1")
    x = np.asarray(values, dtype=float).reshape(-1)
    return np.column_stack([x ** power for power in range(1, degree + 1)])
