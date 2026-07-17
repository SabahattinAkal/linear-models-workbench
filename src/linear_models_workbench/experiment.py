"""Leak-free benchmark suite and visual report generation."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler

from .models import LinearRegressor, LogisticRegressionGD, RegularizedRegressor, polynomial_design


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def select_alpha(features: np.ndarray, target: np.ndarray, alphas: list[float], *, l1_ratio: float) -> tuple[float, dict[str, float]]:
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    scores: dict[str, float] = {}
    for alpha in alphas:
        fold_rmse = []
        for train_index, validation_index in folds.split(features):
            model = RegularizedRegressor(
                l1_alpha=alpha * l1_ratio,
                l2_alpha=alpha * (1 - l1_ratio),
                max_iter=2500,
            ).fit(features[train_index], target[train_index])
            fold_rmse.append(float(np.sqrt(mean_squared_error(target[validation_index], model.predict(features[validation_index])))))
        scores[str(alpha)] = float(np.mean(fold_rmse))
    best = min(alphas, key=lambda value: scores[str(value)])
    return best, scores


def run_workbench(output: str | Path, seed: int = 42) -> dict[str, object]:
    target = Path(output)
    target.mkdir(parents=True, exist_ok=True)
    x, y, true_coef = make_regression(
        n_samples=900, n_features=8, n_informative=5, noise=18.0, coef=True, random_state=seed
    )
    rng = np.random.default_rng(seed)
    x[:, 7] = 0.92 * x[:, 0] + rng.normal(0, 0.15, len(x))
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=seed)
    scaler = StandardScaler().fit(x_train)
    train = scaler.transform(x_train)
    test = scaler.transform(x_test)

    alpha_grid = [0.001, 0.01, 0.05, 0.1, 0.3, 0.7]
    ridge_alpha, ridge_cv = select_alpha(train, y_train, alpha_grid, l1_ratio=0.0)
    lasso_alpha, lasso_cv = select_alpha(train, y_train, alpha_grid, l1_ratio=1.0)
    elastic_alpha, elastic_cv = select_alpha(train, y_train, alpha_grid, l1_ratio=0.5)
    models = {
        "ols": LinearRegressor().fit(train, y_train),
        "ridge": RegularizedRegressor(l2_alpha=ridge_alpha).fit(train, y_train),
        "lasso": RegularizedRegressor(l1_alpha=lasso_alpha).fit(train, y_train),
        "elastic_net": RegularizedRegressor(l1_alpha=elastic_alpha * 0.5, l2_alpha=elastic_alpha * 0.5).fit(train, y_train),
    }
    references = {
        "ols": LinearRegression().fit(train, y_train),
        "ridge": Ridge(alpha=ridge_alpha * len(train)).fit(train, y_train),
        "lasso": Lasso(alpha=lasso_alpha, max_iter=20000).fit(train, y_train),
        "elastic_net": ElasticNet(alpha=elastic_alpha, l1_ratio=0.5, max_iter=20000).fit(train, y_train),
    }
    regression_report: dict[str, object] = {}
    for name, model in models.items():
        prediction = model.predict(test)
        reference_prediction = references[name].predict(test)
        regression_report[name] = {
            "alpha": {"ridge": ridge_alpha, "lasso": lasso_alpha, "elastic_net": elastic_alpha}.get(name, 0.0),
            "metrics": regression_metrics(y_test, prediction),
            "reference_prediction_max_abs_delta": float(np.max(np.abs(prediction - reference_prediction))),
            "nonzero_coefficients": int(np.count_nonzero(np.abs(model.coef_) > 1e-8)),
        }

    class_x, class_y = make_classification(
        n_samples=900, n_features=6, n_informative=4, n_redundant=1, class_sep=1.25, random_state=seed
    )
    cx_train, cx_test, cy_train, cy_test = train_test_split(
        class_x, class_y, test_size=0.25, random_state=seed, stratify=class_y
    )
    class_scaler = StandardScaler().fit(cx_train)
    cx_train = class_scaler.transform(cx_train)
    cx_test = class_scaler.transform(cx_test)
    logistic = LogisticRegressionGD().fit(cx_train, cy_train)
    logistic_reference = LogisticRegression(C=100.0, max_iter=5000, random_state=seed).fit(cx_train, cy_train)
    probability = logistic.predict_proba(cx_test)[:, 1]
    predicted = logistic.predict(cx_test)
    reference_probability = logistic_reference.predict_proba(cx_test)[:, 1]
    logistic_report = {
        "roc_auc": float(roc_auc_score(cy_test, probability)),
        "log_loss": float(log_loss(cy_test, probability)),
        "accuracy": float(accuracy_score(cy_test, predicted)),
        "f1": float(f1_score(cy_test, predicted)),
        "reference_probability_mean_abs_delta": float(np.mean(np.abs(probability - reference_probability))),
    }

    px = np.linspace(-3.0, 3.0, 180)
    py = 3.5 + 2.2 * px - 1.15 * px**2 + rng.normal(0, 1.8, len(px))
    p_train, p_test, py_train, py_test = train_test_split(px, py, test_size=0.25, random_state=seed)
    degree_results: dict[str, dict[str, float]] = {}
    degree_models: dict[int, LinearRegressor] = {}
    for degree in (1, 2, 5):
        model = LinearRegressor().fit(polynomial_design(p_train, degree), py_train)
        degree_models[degree] = model
        degree_results[str(degree)] = regression_metrics(py_test, model.predict(polynomial_design(p_test, degree)))

    report = {
        "seed": seed,
        "regression_dataset": {"samples": len(x), "features": x.shape[1], "test_samples": len(x_test), "multicollinear_feature": 7},
        "cross_validation": {"ridge": ridge_cv, "lasso": lasso_cv, "elastic_net": elastic_cv},
        "regression_models": regression_report,
        "logistic_classification": logistic_report,
        "polynomial_degrees": degree_results,
        "true_generator_coefficients": np.asarray(true_coef).tolist(),
    }
    (target / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    joblib.dump({"scaler": scaler, "models": models}, target / "regression-models.joblib")
    joblib.dump({"scaler": class_scaler, "model": logistic}, target / "logistic-model.joblib")

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (name, model) in zip(axes.ravel(), models.items(), strict=True):
        prediction = model.predict(test)
        ax.scatter(y_test, prediction, s=18, alpha=0.6, color="#2563eb")
        limits = [min(y_test.min(), prediction.min()), max(y_test.max(), prediction.max())]
        ax.plot(limits, limits, "--", color="#ef4444")
        ax.set(title=f"{name.replace('_', ' ').title()} — actual vs predicted", xlabel="actual", ylabel="predicted")
    fig.tight_layout()
    fig.savefig(target / "regression-comparison.png", dpi=160)
    plt.close(fig)

    path_alphas = np.logspace(-3, 0.3, 18)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (name, ratio) in zip(axes, (("Ridge", 0.0), ("Lasso", 1.0), ("Elastic Net", 0.5)), strict=True):
        coefficients = []
        for alpha in path_alphas:
            fitted = RegularizedRegressor(l1_alpha=alpha * ratio, l2_alpha=alpha * (1 - ratio), max_iter=3000).fit(train, y_train)
            coefficients.append(fitted.coef_)
        ax.plot(path_alphas, np.asarray(coefficients))
        ax.set_xscale("log")
        ax.set(title=f"{name} coefficient path", xlabel="alpha", ylabel="standardized coefficient")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(target / "regularization-paths.png", dpi=160)
    plt.close(fig)

    order = np.argsort(px)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(px, py, s=14, alpha=0.45, color="#64748b", label="observations")
    for degree, color in ((1, "#ef4444"), (2, "#2563eb"), (5, "#16a34a")):
        curve = degree_models[degree].predict(polynomial_design(px[order], degree))
        ax.plot(px[order], curve, color=color, label=f"degree {degree}")
    ax.set(title="Polynomial complexity and generalization", xlabel="x", ylabel="target")
    ax.legend()
    fig.tight_layout()
    fig.savefig(target / "polynomial-comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(logistic.loss_curve_, color="#7c3aed")
    axes[0].set(title="Logistic gradient-descent convergence", xlabel="checkpoint (every 10 iterations)", ylabel="regularized log loss")
    axes[1].hist(probability[cy_test == 0], bins=20, alpha=0.7, label="class 0")
    axes[1].hist(probability[cy_test == 1], bins=20, alpha=0.7, label="class 1")
    axes[1].set(title="Held-out probability separation", xlabel="P(class=1)", ylabel="count")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(target / "logistic-diagnostics.png", dpi=160)
    plt.close(fig)
    return report
