"""Pure ensemble utilities used by the inference application."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray


ProbabilityVector = NDArray[np.floating]


def weighted_average(
    probabilities: Mapping[str, ProbabilityVector],
    weights: Mapping[str, float],
) -> ProbabilityVector:
    """Combine aligned probability vectors with normalized positive weights."""
    if not probabilities:
        raise ValueError("At least one probability vector is required.")
    if set(probabilities) != set(weights):
        raise ValueError("Probability and weight keys must match.")

    arrays = {name: np.asarray(values, dtype=float) for name, values in probabilities.items()}
    shapes = {array.shape for array in arrays.values()}
    if len(shapes) != 1:
        raise ValueError("All probability vectors must have the same shape.")

    shape = next(iter(shapes))
    if len(shape) != 1 or shape[0] == 0:
        raise ValueError("Probability vectors must be non-empty and one-dimensional.")

    weight_values = np.asarray([weights[name] for name in arrays], dtype=float)
    if not np.all(np.isfinite(weight_values)) or np.any(weight_values < 0):
        raise ValueError("Weights must be finite and non-negative.")
    if weight_values.sum() <= 0:
        raise ValueError("At least one weight must be positive.")

    matrix = np.stack([arrays[name] for name in arrays])
    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError("Probabilities must be finite and non-negative.")

    normalized_weights = weight_values / weight_values.sum()
    return np.average(matrix, axis=0, weights=normalized_weights)


def select_prediction(
    probabilities: ProbabilityVector,
    labels: Mapping[int, str],
    threshold: float,
) -> tuple[str, float, bool]:
    """Return the top label, its confidence, and whether it clears the threshold."""
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Probabilities must be a non-empty one-dimensional vector.")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    index = int(np.argmax(values))
    if index not in labels:
        raise KeyError(f"Missing label for class index {index}.")

    confidence = float(values[index])
    return labels[index], confidence, confidence >= threshold
