from typing import Optional, Tuple, Union
import numpy as np
from sklearn.linear_model import LogisticRegression
from .config import EigenEdgeConfig

_DEFAULT_CONFIG = EigenEdgeConfig()

def clip_probabilities(
    probs: Union[float, np.ndarray],
    eps: float = _DEFAULT_CONFIG.prob_clip_eps,
) -> Optional[Union[float, np.ndarray]]:
    """Clip probabilities away from zero and one."""
    if not 0 < eps < 0.5:
        print("eps must be greater than 0 and less than 0.5")
        return None

    try:
        values = np.asarray(probs, dtype=float)
    except (TypeError, ValueError):
        print("probs must be a number or a NumPy array")
        return None
    if not np.all(np.isfinite(values)):
        print("probs must contain only finite numbers")
        return None

    clipped = np.clip(values, eps, 1.0 - eps)
    if np.isscalar(probs):
        return float(clipped)
    return clipped


def logit(
    probs: Union[float, np.ndarray],
) -> Optional[Union[float, np.ndarray]]:
    """Convert probabilities strictly between zero and one to log-odds."""
    try:
        values = np.asarray(probs, dtype=float)
    except (TypeError, ValueError):
        print("probs must be a number or a NumPy array")
        return None
    if not np.all(np.isfinite(values)):
        print("probs must contain only finite numbers")
        return None
    if not np.all((values > 0.0) & (values < 1.0)):
        print("probs must contain values strictly between 0 and 1")
        return None

    logits = np.log(values) - np.log1p(-values)
    if np.isscalar(probs):
        return float(logits)
    return logits


def expit(
    logits: Union[float, np.ndarray],
) -> Optional[Union[float, np.ndarray]]:
    """Convert log-odds to probabilities without overflowing."""
    try:
        values = np.asarray(logits, dtype=float)
    except (TypeError, ValueError):
        print("logits must be a number or a NumPy array")
        return None
    if not np.all(np.isfinite(values)):
        print("logits must contain only finite real values")
        return None

    probabilities = np.exp(-np.logaddexp(0.0, -values))
    probabilities = np.clip(
        probabilities,
        np.nextafter(0.0, 1.0),
        np.nextafter(1.0, 0.0),
    )
    if np.isscalar(logits):
        return float(probabilities)
    return probabilities


class CalibratedProbabilityModel:
    """Blend historical model predictions with market probabilities."""

    def __init__(
        self,
        prob_clip_eps: float = _DEFAULT_CONFIG.prob_clip_eps,
    ) -> None:
        try:
            prob_clip_eps = float(prob_clip_eps)
        except (TypeError, ValueError):
            print("prob_clip_eps must be a number; using the configured default")
            prob_clip_eps = _DEFAULT_CONFIG.prob_clip_eps
        if not 0 < prob_clip_eps < 0.5:
            print(
                "prob_clip_eps must be greater than 0 and less than 0.5; "
                "using the configured default"
            )
            prob_clip_eps = _DEFAULT_CONFIG.prob_clip_eps

        self.prob_clip_eps = float(prob_clip_eps)
        self.classifier: Optional[LogisticRegression] = None
        self.fallback_probability: Optional[float] = None
        self.n_features_in_: Optional[int] = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> Optional["CalibratedProbabilityModel"]:
        """Fit using historical rows only; exclude the current prediction row."""
        try:
            features = np.asarray(X_train, dtype=float)
            outcomes = np.asarray(y_train)
        except (TypeError, ValueError):
            print("X_train and y_train must contain valid numeric data")
            return None

        if features.ndim != 2:
            print("X_train must be a 2D array of historical features")
            return None
        if outcomes.ndim != 1:
            print("y_train must be a 1D array of binary outcomes")
            return None
        if outcomes.shape[0] != features.shape[0]:
            print("X_train and y_train must contain the same number of rows")
            return None
        if features.shape[0] == 0:
            print("X_train and y_train must contain at least one training row")
            return None
        if features.shape[1] == 0:
            print("X_train must contain at least one feature")
            return None
        if not np.all(np.isfinite(features)):
            print("X_train must contain only finite feature values")
            return None
        if not np.all(np.isin(outcomes, [0, 1])):
            print("y_train must contain only binary outcomes 0 and 1")
            return None

        classes = np.unique(outcomes)
        classifier = None
        fallback_probability = None
        if classes.size == 1:
            fallback_probability = (
                1.0 - self.prob_clip_eps if classes[0] == 1 else self.prob_clip_eps
            )
        else:
            classifier = LogisticRegression(max_iter=1000)
            try:
                classifier.fit(features, outcomes.astype(int, copy=False))
            except ValueError as error:
                print(f"Could not fit the probability model: {error}")
                return None

        self.classifier = classifier
        self.fallback_probability = fallback_probability
        self.n_features_in_ = features.shape[1]
        return self

    def predict_calibrated(
        self,
        x_row: np.ndarray,
        market_prob: float,
        blend_weight: float,
    ) -> Optional[Tuple[float, float]]:
        """Return the clipped model probability and its market-blended value."""
        if self.n_features_in_ is None:
            print("model must be fit before calling predict_calibrated")
            return None

        try:
            features = np.asarray(x_row, dtype=float)
        except (TypeError, ValueError):
            print("x_row must contain valid numeric features")
            return None
        if features.ndim != 1:
            print("x_row must be a 1D array")
            return None
        if features.shape[0] != self.n_features_in_:
            print(
                f"x_row must contain {self.n_features_in_} features; "
                f"got {features.shape[0]}"
            )
            return None
        if not np.all(np.isfinite(features)):
            print("x_row must contain only finite feature values")
            return None
        try:
            blend_weight = float(blend_weight)
        except (TypeError, ValueError):
            print("blend_weight must be a number between 0 and 1 inclusive")
            return None
        if not np.isfinite(blend_weight) or not 0.0 <= blend_weight <= 1.0:
            print("blend_weight must be between 0 and 1 inclusive")
            return None

        if self.classifier is not None:
            class_1_index = int(np.flatnonzero(self.classifier.classes_ == 1)[0])
            raw_probability = float(
                self.classifier.predict_proba(features.reshape(1, -1))[0, class_1_index]
            )
        else:
            if self.fallback_probability is None:
                print("model has no fitted classifier or fallback probability")
                return None
            raw_probability = self.fallback_probability

        model_probability = clip_probabilities(raw_probability, self.prob_clip_eps)
        market_probability = clip_probabilities(market_prob, self.prob_clip_eps)
        if model_probability is None or market_probability is None:
            return None
        model_probability = float(model_probability)
        market_probability = float(market_probability)

        if blend_weight == 0.0:
            calibrated_probability = market_probability
        elif blend_weight == 1.0:
            calibrated_probability = model_probability
        else:
            model_logit = logit(model_probability)
            market_logit = logit(market_probability)
            if model_logit is None or market_logit is None:
                return None
            blended_logit = (
                (1.0 - blend_weight) * market_logit
                + blend_weight * model_logit
            )
            blended_probability = expit(blended_logit)
            if blended_probability is None:
                return None
            calibrated_probability = clip_probabilities(
                blended_probability, self.prob_clip_eps
            )
            if calibrated_probability is None:
                return None
            calibrated_probability = float(calibrated_probability)

        return model_probability, calibrated_probability
