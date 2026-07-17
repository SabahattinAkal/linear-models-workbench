import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

from linear_models_workbench.models import LinearRegressor, LogisticRegressionGD, RegularizedRegressor, polynomial_design


def test_closed_form_matches_sklearn() -> None:
    rng = np.random.default_rng(4)
    x = rng.normal(size=(120, 4))
    y = 2.0 + x @ np.array([1.5, -2.0, 0.4, 3.0]) + rng.normal(0, 0.05, len(x))
    ours = LinearRegressor().fit(x, y)
    reference = LinearRegression().fit(x, y)
    np.testing.assert_allclose(ours.predict(x), reference.predict(x), atol=1e-8)


def test_regularization_shrinks_coefficients() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=(180, 5))
    y = x[:, 0] * 3.0 + rng.normal(0, 0.2, len(x))
    unregularized = RegularizedRegressor(max_iter=2500).fit(x, y)
    lasso = RegularizedRegressor(l1_alpha=0.5, max_iter=2500).fit(x, y)
    assert np.linalg.norm(lasso.coef_, ord=1) < np.linalg.norm(unregularized.coef_, ord=1)
    assert np.count_nonzero(lasso.coef_) <= np.count_nonzero(unregularized.coef_)


def test_logistic_probabilities_track_reference() -> None:
    rng = np.random.default_rng(9)
    x = rng.normal(size=(300, 3))
    y = (x[:, 0] - 0.7 * x[:, 1] + 0.3 * x[:, 2] > 0).astype(int)
    ours = LogisticRegressionGD(l2_alpha=0.001, max_iter=4000).fit(x, y)
    reference = LogisticRegression(C=1000, max_iter=4000).fit(x, y)
    ours_probability = ours.predict_proba(x)[:, 1]
    reference_probability = reference.predict_proba(x)[:, 1]
    correlation = np.corrcoef(ours_probability, reference_probability)[0, 1]
    assert correlation > 0.96
    assert np.mean(np.abs(ours_probability - reference_probability)) < 0.08


def test_polynomial_design() -> None:
    result = polynomial_design(np.array([2.0, 3.0]), degree=3)
    np.testing.assert_array_equal(result, np.array([[2.0, 4.0, 8.0], [3.0, 9.0, 27.0]]))
