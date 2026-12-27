from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, f1_score


def compute_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }


def save_metrics(path: Path, payload: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def load_metrics(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate_f1_gate(
    candidate_macro_f1: float,
    baseline_metrics_path: Path,
    metric_key: str = "macro_f1",
    min_delta: float = 0.0,
) -> dict[str, Any]:
    baseline = load_metrics(baseline_metrics_path)
    baseline_f1 = float(baseline[metric_key])
    delta = float(candidate_macro_f1 - baseline_f1)
    passed = delta > min_delta
    return {
        "gate_metric": metric_key,
        "baseline_path": str(baseline_metrics_path),
        "baseline_f1": baseline_f1,
        "candidate_f1": float(candidate_macro_f1),
        "delta": delta,
        "min_delta": float(min_delta),
        "passed": passed,
    }