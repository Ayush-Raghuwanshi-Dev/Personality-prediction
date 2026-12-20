from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping, TypedDict


class ModelParameters(TypedDict):
    classes: list[int]
    feature_names: list[str]
    mean: list[float]
    scale: list[float]
    coefficients: list[list[float]]
    intercepts: list[float]


def load_model_parameters(path: Path) -> ModelParameters:
    with path.open(encoding="utf-8") as model_file:
        return json.load(model_file)


def predict_personality(
    answers: Mapping[str, float],
    parameters: ModelParameters,
) -> tuple[int, dict[int, float]]:
    scaled_values = [
        (answers[feature] - mean) / scale
        for feature, mean, scale in zip(
            parameters["feature_names"],
            parameters["mean"],
            parameters["scale"],
        )
    ]
    logits = [
        intercept
        + sum(coefficient * value for coefficient, value in zip(weights, scaled_values))
        for weights, intercept in zip(
            parameters["coefficients"],
            parameters["intercepts"],
        )
    ]

    largest_logit = max(logits)
    exponentials = [math.exp(logit - largest_logit) for logit in logits]
    total = sum(exponentials)
    scores = [value / total for value in exponentials]
    best_index = max(range(len(logits)), key=logits.__getitem__)

    return parameters["classes"][best_index], dict(zip(parameters["classes"], scores))
