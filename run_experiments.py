"""Запуск экспериментов ЛР3 и обновление experiment_results.json."""

#Госсен Арсений - линейная регрессия на Student_Performance.csv.
#Горнак Виктория - логистическая регрессия на german.csv и её метрики.
#Латфуллин Вячеслав - сравнение моделей, запуск общего эксперимента, experiment_results.json и REPORT.md.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from grader_contracts.linear_models import ClassificationInput, RegressionInput
from linear_models import compare_classical_models, train_linear_regression


def main() -> None:
    project_dir = Path(__file__).resolve().parent

    # Регрессия: детерминированное разбиение 80/20.
    student = pd.read_csv(project_dir / "Student_Performance.csv")
    student["Extracurricular Activities"] = student["Extracurricular Activities"].map(
        {"Yes": 1, "No": 0}
    )
    x_reg = student.drop(columns="Performance Index").to_numpy(dtype=float)
    y_reg = student["Performance Index"].to_numpy(dtype=float)
    x_train_reg, x_test_reg, y_train_reg, y_test_reg = train_test_split(
        x_reg, y_reg, test_size=0.2, random_state=42
    )
    regression = train_linear_regression(
        RegressionInput(x_train_reg, y_train_reg, x_test_reg, y_test_reg)
    )
    test_mse = float(np.mean((np.asarray(regression.predictions) - y_test_reg) ** 2))

    # Классификация: CSV с разделителем ;, целевая переменная в первом столбце.
    german = pd.read_csv(project_dir / "german.csv", sep=";")
    x = german.iloc[:, 1:].to_numpy(dtype=float)
    y = german.iloc[:, 0].to_numpy(dtype=int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    comparison = compare_classical_models(
        ClassificationInput(x_train, y_train, x_test, y_test)
    )

    def as_json_metrics(metrics: object) -> dict[str, float]:
        return {
            name: float(getattr(metrics, name))
            for name in ("roc_auc", "accuracy", "precision", "recall", "f1")
        }

    result = {
        "linear_regression": {"test_mse": test_mse},
        "classification": {
            "own_logistic": as_json_metrics(comparison.own_logistic),
            "logistic_regression": as_json_metrics(comparison.logistic_regression),
            "decision_tree": as_json_metrics(comparison.decision_tree),
            "knn": as_json_metrics(comparison.knn),
        },
    }
    output_path = project_dir / "experiment_results.json"
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
