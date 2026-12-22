# SVM Margin Classifier

A dependency-free Python implementation of a linear support-vector machine trained from scratch with subgradient descent on the hinge-loss objective. Multiclass problems use one-vs-rest models, and the API exposes decision scores plus a compact loss history for inspection.

## Why this project

The portfolio includes trees, random forests, neural networks, nearest neighbors, regression, clustering, recommenders, text models, and monitoring tools. This project adds maximum-margin learning: instead of modeling class probabilities, it learns separating hyperplanes that favor a wide geometric margin.

## Quick start

```bash
python -m unittest discover -s tests -v
PYTHONPATH=. python -m svm_classifier.cli --data examples/points.csv --epochs 400 --learning-rate 0.03
```

The CSV demo expects numeric `x1`, `x2`, and string `label` columns.

## Methodology

For each class, the classifier assigns a positive target to that class and negative targets to all other classes. It minimizes regularized hinge loss with deterministic subgradient updates. A prediction is the class whose one-vs-rest hyperplane has the largest decision score. The implementation intentionally keeps the optimization loop visible rather than relying on a machine-learning framework.

## Limitations

This educational estimator supports numeric features and linear boundaries only. It does not perform feature scaling, kernel methods, probability calibration, or sophisticated optimizer scheduling. Scaling inputs is recommended when feature magnitudes differ substantially.

## Project structure

```text
svm_classifier/model.py       linear SVM and one-vs-rest training
svm_classifier/cli.py         CSV command-line demo
examples/points.csv           linearly separable sample data
tests/test_model.py           five unit tests
```

MIT licensed. No third-party runtime dependencies.
