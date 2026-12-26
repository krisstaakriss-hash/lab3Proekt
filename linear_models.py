"""Собственные линейные модели и сравнение с классическими алгоритмами."""

#Госсен Арсений - линейная регрессия на Student_Performance.csv.
#Горнак Виктория - логистическая регрессия на german.csv и её метрики.
#Латфуллин Вячеслав - сравнение моделей, запуск общего эксперимента, experiment_results.json и REPORT.md.

from __future__ import annotations

import numpy as np

from dataclasses import dataclass

from grader_contracts.linear_models import (
    BaselineComparisonResult,
    ClassificationInput,
    ClassificationMetrics,
    ClassificationResult,
    RegressionInput,
    RegressionResult,
)


@dataclass(frozen=True)
class ExtendedBaselineComparisonResult(BaselineComparisonResult):
    """Результат сравнения с дополнительными метриками собственной модели."""

    own_logistic: ClassificationMetrics


def _as_feature_matrix(values: object) -> np.ndarray:
    """Преобразовать признаки в двумерный массив чисел."""
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError("Признаки должны быть двумерным массивом.")
    return array


def train_linear_regression(data: RegressionInput) -> RegressionResult:
    """Обучить собственную линейную регрессию пакетным градиентным спуском."""
    x_train = _as_feature_matrix(data.train_features)
    x_test = _as_feature_matrix(data.test_features)
    y_train = np.asarray(data.train_target, dtype=float).reshape(-1)

    if x_train.shape[0] != y_train.size:
        raise ValueError("Количество объектов и целевых значений не совпадает.")
    if x_train.shape[1] != x_test.shape[1]:
        raise ValueError("Число признаков train и test должно совпадать.")
    if y_train.size == 0:
        raise ValueError("Обучающая выборка не должна быть пустой.")

    x_mean = x_train.mean(axis=0)
    x_scale = x_train.std(axis=0)
    x_scale[x_scale == 0] = 1.0
    x_scaled = (x_train - x_mean) / x_scale
    x_test_scaled = (x_test - x_mean) / x_scale

    y_mean = float(y_train.mean())
    y_scale = float(y_train.std())
    if y_scale == 0:
        y_scale = 1.0
    y_scaled = (y_train - y_mean) / y_scale

    weights_scaled = np.zeros(x_train.shape[1], dtype=float)
    bias_scaled = 0.0
    losses: list[float] = []
    sample_count = y_train.size

    for _ in range(data.epochs):
        errors = x_scaled @ weights_scaled + bias_scaled - y_scaled
        weights_scaled -= data.learning_rate * (2.0 / sample_count) * (x_scaled.T @ errors)
        bias_scaled -= data.learning_rate * 2.0 * float(errors.mean())

        predictions_scaled = x_scaled @ weights_scaled + bias_scaled
        predictions = predictions_scaled * y_scale + y_mean
        losses.append(float(np.mean((predictions - y_train) ** 2)))

    weights = weights_scaled * y_scale / x_scale
    bias = y_mean + y_scale * bias_scaled - float(np.dot(weights, x_mean))
    test_predictions = x_test @ weights + bias

    return RegressionResult(
        weights=weights,
        bias=float(bias),
        loss_history=losses,
        predictions=test_predictions,
    )


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """Численно устойчивая сигмоида."""
    logits = np.clip(logits, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-logits))


def train_logistic_classifier(data: ClassificationInput) -> ClassificationResult:
    """Обучить бинарную логистическую регрессию пакетным градиентным спуском."""
    x_train = _as_feature_matrix(data.train_features)
    x_test = _as_feature_matrix(data.test_features)
    y_train = np.asarray(data.train_target, dtype=float).reshape(-1)

    if x_train.shape[0] != y_train.size:
        raise ValueError("Количество объектов и целевых значений не совпадает.")
    if x_train.shape[1] != x_test.shape[1]:
        raise ValueError("Число признаков train и test должно совпадать.")
    if y_train.size == 0:
        raise ValueError("Обучающая выборка не должна быть пустой.")
    if not np.isin(y_train, [0.0, 1.0]).all():
        raise ValueError("Целевые метки должны быть бинарными: 0 и 1.")

    x_mean = x_train.mean(axis=0)
    x_scale = x_train.std(axis=0)
    x_scale[x_scale == 0] = 1.0
    x_scaled = (x_train - x_mean) / x_scale
    x_test_scaled = (x_test - x_mean) / x_scale

    weights_scaled = np.zeros(x_train.shape[1], dtype=float)
    bias_scaled = 0.0
    losses: list[float] = []
    sample_count = y_train.size
    epsilon = 1e-15

    for _ in range(data.epochs):
        probabilities = _sigmoid(x_scaled @ weights_scaled + bias_scaled)
        errors = probabilities - y_train
        weights_scaled -= data.learning_rate * (x_scaled.T @ errors) / sample_count
        bias_scaled -= data.learning_rate * float(errors.mean())

        updated_probabilities = np.clip(
            _sigmoid(x_scaled @ weights_scaled + bias_scaled), epsilon, 1.0 - epsilon
        )
        loss = -np.mean(
            y_train * np.log(updated_probabilities)
            + (1.0 - y_train) * np.log(1.0 - updated_probabilities)
        )
        losses.append(float(loss))

    weights = weights_scaled / x_scale
    bias = bias_scaled - float(np.dot(weights, x_mean))
    test_probabilities = _sigmoid(x_test @ weights + bias)
    test_predictions = (test_probabilities >= 0.5).astype(int)

    return ClassificationResult(
        weights=weights,
        bias=float(bias),
        loss_history=losses,
        probabilities=test_probabilities,
        predictions=test_predictions,
    )


def _classification_metrics(y_true: object, probabilities: object) -> ClassificationMetrics:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

    true_labels = np.asarray(y_true, dtype=int).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    predictions = (probabilities >= 0.5).astype(int)
    auc = roc_auc_score(true_labels, probabilities) if np.unique(true_labels).size > 1 else 0.5
    return ClassificationMetrics(
        roc_auc=float(auc),
        accuracy=float(accuracy_score(true_labels, predictions)),
        precision=float(precision_score(true_labels, predictions, zero_division=0)),
        recall=float(recall_score(true_labels, predictions, zero_division=0)),
        f1=float(f1_score(true_labels, predictions, zero_division=0)),
    )


def compare_classical_models(data: ClassificationInput) -> BaselineComparisonResult:
    """Сравнить собственную логистическую регрессию, дерево и KNN на одном split.

    Результат содержит метрики трёх baseline из контракта и дополнительное поле
    own_logistic с метриками реализованного градиентным спуском классификатора.
    """
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.neighbors import KNeighborsClassifier

    x_train = _as_feature_matrix(data.train_features)
    x_test = _as_feature_matrix(data.test_features)
    y_train = np.asarray(data.train_target, dtype=int).reshape(-1)
    y_test = np.asarray(data.test_target, dtype=int).reshape(-1)

    if not np.isin(y_train, [0, 1]).all() or not np.isin(y_test, [0, 1]).all():
        raise ValueError("Целевые метки должны быть бинарными: 0 и 1.")

    own_model = train_logistic_classifier(data)
    own_metrics = _classification_metrics(y_test, own_model.probabilities)
    logistic = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)
    )
    tree = DecisionTreeClassifier(random_state=42)
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))

    logistic.fit(x_train, y_train)
    tree.fit(x_train, y_train)
    knn.fit(x_train, y_train)

    return ExtendedBaselineComparisonResult(
        logistic_regression=_classification_metrics(y_test, logistic.predict_proba(x_test)[:, 1]),
        decision_tree=_classification_metrics(y_test, tree.predict_proba(x_test)[:, 1]),
        knn=_classification_metrics(y_test, knn.predict_proba(x_test)[:, 1]),
        own_logistic=own_metrics,
    )
