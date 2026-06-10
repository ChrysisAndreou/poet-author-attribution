import numpy as np
import pytest

from ensemble import select_prediction, weighted_average


def test_weighted_average_normalizes_weights():
    result = weighted_average(
        {
            "first": np.array([0.8, 0.2]),
            "second": np.array([0.2, 0.8]),
        },
        {"first": 3.0, "second": 1.0},
    )

    np.testing.assert_allclose(result, np.array([0.65, 0.35]))


def test_weighted_average_rejects_mismatched_models():
    with pytest.raises(ValueError, match="keys must match"):
        weighted_average(
            {"first": np.array([0.5, 0.5])},
            {"second": 1.0},
        )


def test_select_prediction_applies_threshold():
    label, confidence, accepted = select_prediction(
        np.array([0.49, 0.51]),
        {0: "A", 1: "B"},
        threshold=0.50,
    )

    assert label == "B"
    assert confidence == pytest.approx(0.51)
    assert accepted is True


def test_select_prediction_marks_low_confidence():
    _, _, accepted = select_prediction(
        np.array([0.40, 0.35, 0.25]),
        {0: "A", 1: "B", 2: "C"},
        threshold=0.50,
    )

    assert accepted is False
