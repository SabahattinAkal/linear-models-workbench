# Linear Models Workbench

[![CI](https://github.com/SabahattinAkal/linear-models-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/SabahattinAkal/linear-models-workbench/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Linear Models Workbench implements ordinary least squares, polynomial
regression, Ridge, Lasso, Elastic Net, and logistic regression from first
principles with NumPy, then checks their predictions against scikit-learn on
held-out data.

The project consolidates six small regression exercises from my 2022 Erasmus
period into one reproducible statistical engineering portfolio. The untouched
linear-regression origin is preserved in the `archive/erasmus-2022` branch and
`erasmus-2022-original` tag; the other historical repositories link here.

## Verified benchmark

![Held-out regression predictions](artifacts/demo/regression-comparison.png)

The synthetic regression benchmark deliberately contains a strongly
multicollinear feature. Hyperparameters are chosen through five-fold
cross-validation on the training partition only; the test partition is used
once for the published MAE, RMSE, and R².

| Held-out model | MAE | RMSE | R² | Selected alpha |
|---|---:|---:|---:|---:|
| OLS | 14.946 | 18.422 | 0.98418 | 0 |
| Ridge | 14.963 | 18.442 | 0.98415 | 0.001 |
| Lasso | 15.008 | 18.491 | 0.98407 | 0.300 |
| Elastic Net | 14.956 | 18.430 | 0.98417 | 0.001 |

![Regularization coefficient paths](artifacts/demo/regularization-paths.png)

Coefficient paths show the central difference between penalties: Ridge shrinks
continuously, Lasso can set coefficients exactly to zero, and Elastic Net
combines both behaviours.

![Polynomial complexity comparison](artifacts/demo/polynomial-comparison.png)

![Logistic diagnostics](artifacts/demo/logistic-diagnostics.png)

| Logistic held-out metric | Value |
|---|---:|
| ROC-AUC | 0.8304 |
| Log loss | 0.5210 |
| Accuracy | 0.7511 |
| F1 | 0.7282 |

The degree-2 polynomial achieved held-out R² `0.8371`, compared with `0.5553`
for degree 1 and `0.8230` for degree 5, illustrating both underfitting and the
beginning of unnecessary model complexity.

All selected alphas, fold scores, metrics, coefficient counts, reference-model
deltas, generator coefficients, and seed are committed in
[`artifacts/demo/report.json`](artifacts/demo/report.json).

## Models and optimization

| Model | Implementation | Core idea |
|---|---|---|
| Ordinary least squares | Pseudoinverse normal equation | Minimize squared residuals |
| Polynomial regression | Explicit power-basis design + OLS | Linear model in nonlinear features |
| Ridge | Proximal-gradient engine with L2 only | Shrink correlated coefficients |
| Lasso | Proximal soft-thresholding with L1 only | Sparse feature selection |
| Elastic Net | L1 + L2 proximal updates | Sparse, stable grouped shrinkage |
| Logistic regression | Batch gradient descent | Binary class probabilities |

The intercept is never regularized. Feature scaling is fit only on the training
partition. Classification probabilities are clipped only while evaluating log
loss, not during model fitting.

## Features

- Six related models exposed through a consistent NumPy API
- Closed-form OLS/Ridge algebra and proximal-gradient L1/L2 optimization
- Numerically stable sigmoid and binary cross-entropy training
- Five-fold training-only hyperparameter selection
- MAE, RMSE, R², ROC-AUC, log loss, accuracy, and F1
- Prediction-delta checks against scikit-learn reference estimators
- Regularization paths, polynomial complexity, convergence, and probability plots
- Multicollinearity experiment and exact machine-readable report
- Serialized model bundles, FastAPI inference, Docker, CI, and unit tests

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e .[dev,web]

linear-models-workbench --output artifacts/local --seed 42
pytest -q
```

The benchmark uses deterministic generated data, so no external download or
ambiguous dataset license is involved.

## Evaluation flow

```text
generated independent-sample dataset
  └── reproducible shuffled train/test split
        ├── train-only scaler
        ├── five-fold CV ──> choose penalty strength
        └── fit final model
                              untouched test ──> final metrics
```

The reference estimators see exactly the same transformed train and test data.
Their purpose is not to replace the from-scratch implementations but to catch
scaling, sign, intercept, and penalty mistakes.

## API and Docker

```bash
uvicorn app.main:app --reload
docker build -t linear-models-workbench .
docker run --rm -p 8000:8000 linear-models-workbench
```

`POST /predict/{model_name}` supports `ols`, `ridge`, `lasso`, and
`elastic_net`. Supply the eight raw feature values; the committed training
scaler is applied inside the service.

## Repository layout

```text
src/linear_models_workbench/
├── models.py        # OLS, proximal regularization, logistic GD, polynomials
├── experiment.py    # datasets, CV, references, metrics, visual artifacts
└── cli.py           # reproducible benchmark command
app/main.py          # FastAPI inference service
tests/               # algebra, shrinkage, logistic, and feature contracts
artifacts/demo/      # real reports, models, and figures
```

## Statistical cautions

- Synthetic data proves the pipeline is controlled; it does not establish
  performance in a business domain.
- Coefficients are not causal effects merely because a model is linear.
- Polynomial power bases become numerically unstable at high degree.
- Cross-validation reduces selection bias but cannot repair a shifted or
  unrepresentative dataset.
- Sparse coefficients depend on scale, alpha, and correlated alternatives.

## Türkçe özet

Bu çalışma doğrusal, polinomal, Ridge, Lasso, Elastic Net ve lojistik regresyon
algoritmalarını NumPy ile sıfırdan uygular. Ölçekleme ve cross-validation sadece
eğitim verisinde yapılır; final test verisine model seçimi sırasında bakılmaz.
Sonuçlar aynı veriyi kullanan scikit-learn modelleriyle karşılaştırılır ve tüm
metrikler, katsayı yolları, grafikler ile model artefaktları repoya eklenir.

## License

[MIT](LICENSE)
