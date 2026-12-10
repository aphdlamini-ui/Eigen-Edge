import numpy as np
import pytest

from src.config import EigenEdgeConfig
from src.prob_model import (
    CalibratedProbabilityModel,
    clip_probabilities,
    expit,
    logit,
)


def test_clip_probabilities_clips_scalar_and_uses_config_default():
    eps = EigenEdgeConfig().prob_clip_eps

    clipped = clip_probabilities(0.0)

    assert clipped == pytest.approx(eps)
    assert isinstance(clipped, float)


def test_clip_probabilities_clips_array_and_preserves_shape():
    probs = np.array([-0.2, 0.0, 0.25, 1.0, 1.2])
    eps = 1e-3

    clipped = clip_probabilities(probs, eps)

    assert isinstance(clipped, np.ndarray)
    assert clipped.shape == probs.shape
    assert np.allclose(clipped, [eps, eps, 0.25, 1.0 - eps, 1.0 - eps])
    assert np.all((clipped > 0.0) & (clipped < 1.0))


@pytest.mark.parametrize("eps", [0.0, -0.1, 0.5, 1.0])
def test_clip_probabilities_prints_for_invalid_eps(eps, capfd):
    result = clip_probabilities(0.5, eps)

    assert result is None
    assert "eps must be greater than 0 and less than 0.5" in capfd.readouterr().out


def test_logit_converts_scalar_and_array_probabilities():
    assert logit(0.5) == pytest.approx(0.0)
    assert isinstance(logit(0.5), float)

    probs = np.array([0.1, 0.5, 0.9])
    logits = logit(probs)

    assert isinstance(logits, np.ndarray)
    assert logits.shape == probs.shape
    assert np.allclose(logits, np.log(probs / (1.0 - probs)))


@pytest.mark.parametrize("probs", [0.0, 1.0, np.array([0.2, 1.0])])
def test_logit_prints_for_probabilities_outside_open_unit_interval(probs, capfd):
    result = logit(probs)

    assert result is None
    assert "strictly between 0 and 1" in capfd.readouterr().out


def test_expit_is_stable_for_large_logits_and_preserves_shape():
    logits = np.array([-1000.0, -2.0, 0.0, 2.0, 1000.0])

    probabilities = expit(logits)

    assert isinstance(probabilities, np.ndarray)
    assert probabilities.shape == logits.shape
    assert np.all(np.isfinite(probabilities))
    assert np.all((probabilities > 0.0) & (probabilities < 1.0))
    assert np.allclose(probabilities[1:4], [1 / (1 + np.exp(2)), 0.5, 1 / (1 + np.exp(-2))])


@pytest.mark.parametrize("logits", [-1000.0, 0.0, 1000.0])
def test_expit_returns_float_for_scalar_input(logits):
    probability = expit(logits)

    assert isinstance(probability, float)
    assert 0.0 < probability < 1.0


@pytest.mark.parametrize("logits", [np.inf, np.nan])
def test_expit_prints_for_non_finite_input(logits, capfd):
    result = expit(logits)

    assert result is None
    assert "finite real values" in capfd.readouterr().out


def test_calibrated_model_fits_binary_classifier_and_blends_logits(monkeypatch):
    model = CalibratedProbabilityModel()
    X_train = np.array([[0.0], [1.0], [2.0], [3.0]])
    y_train = np.array([0, 0, 1, 1])
    assert model.fit(X_train, y_train) is model
    assert model.classifier is not None

    p_raw = expit(1.0)
    monkeypatch.setattr(
        model.classifier,
        "predict_proba",
        lambda _: np.array([[1.0 - p_raw, p_raw]]),
    )
    clipped_raw, calibrated = model.predict_calibrated(
        np.array([1.5]),
        market_prob=0.5,
        blend_weight=0.5,
    )

    assert clipped_raw == pytest.approx(0.73105858)
    assert calibrated == pytest.approx(0.62245933)


@pytest.mark.parametrize(
    ("outcome", "expected_probability"),
    [(0, 1e-4), (1, 1.0 - 1e-4)],
)
def test_calibrated_model_uses_clipped_single_class_fallback(
    outcome,
    expected_probability,
):
    model = CalibratedProbabilityModel()
    model.fit(np.array([[0.0], [1.0]]), np.array([outcome, outcome]))

    assert model.classifier is None
    assert model.fallback_probability == pytest.approx(expected_probability)
    raw, calibrated = model.predict_calibrated(
        np.array([0.5]),
        market_prob=0.0,
        blend_weight=1.0,
    )
    assert raw == pytest.approx(expected_probability)
    assert calibrated == pytest.approx(expected_probability)


def test_calibrated_model_blend_endpoints_and_market_clipping():
    model = CalibratedProbabilityModel().fit(
        np.array([[0.0], [1.0]]),
        np.array([0, 0]),
    )

    raw, market_only = model.predict_calibrated(np.array([0.5]), 1.0, 0.0)
    assert market_only == 1.0 - model.prob_clip_eps
    _, model_only = model.predict_calibrated(np.array([0.5]), 0.5, 1.0)
    assert model_only == raw


@pytest.mark.parametrize(
    ("X_train", "y_train", "message"),
    [
        (np.array([0.0, 1.0]), np.array([0, 1]), "X_train must be a 2D array"),
        (np.array([[0.0], [1.0]]), np.array([[0, 1]]), "y_train must be a 1D array"),
        (np.array([[0.0], [1.0]]), np.array([0]), "same number of rows"),
        (np.empty((0, 1)), np.array([]), "at least one training row"),
        (np.array([[0.0], [1.0]]), np.array([0, 2]), "only binary outcomes"),
    ],
)
def test_calibrated_model_prints_for_invalid_training_data(
    X_train,
    y_train,
    message,
    capfd,
):
    result = CalibratedProbabilityModel().fit(X_train, y_train)

    assert result is None
    assert message in capfd.readouterr().out


def test_calibrated_model_prints_for_invalid_prediction_inputs(capfd):
    model = CalibratedProbabilityModel()
    result = model.predict_calibrated(np.array([0.0]), 0.5, 0.5)
    assert result is None
    assert "model must be fit" in capfd.readouterr().out

    model.fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
    result = model.predict_calibrated(np.array([[0.0]]), 0.5, 0.5)
    assert result is None
    assert "x_row must be a 1D array" in capfd.readouterr().out

    result = model.predict_calibrated(np.array([0.0, 1.0]), 0.5, 0.5)
    assert result is None
    assert "must contain 1 features" in capfd.readouterr().out

    result = model.predict_calibrated(np.array([0.0]), 0.5, 1.1)
    assert result is None
    assert "blend_weight must be between 0 and 1" in capfd.readouterr().out
