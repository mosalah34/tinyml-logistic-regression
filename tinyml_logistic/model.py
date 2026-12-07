"""A small logistic regression with a float and an int8 inference path."""

from __future__ import annotations

import math
from typing import List, Sequence

from .quantize import quantize_symmetric

_LOGIT_CLAMP = 60.0


def sigmoid(z: float) -> float:
    """Numerically safe logistic function."""
    if z >= _LOGIT_CLAMP:
        return 1.0
    if z <= -_LOGIT_CLAMP:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


class LogisticModel:
    """Binary logistic regression trained with batch gradient descent."""

    def __init__(
        self,
        n_features: int,
        learning_rate: float = 0.1,
        epochs: int = 400,
        l2: float = 0.0,
    ) -> None:
        if n_features < 1:
            raise ValueError("n_features must be >= 1")
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if epochs < 1:
            raise ValueError("epochs must be >= 1")
        if l2 < 0.0:
            raise ValueError("l2 must be >= 0")
        self.n_features = n_features
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.weights: List[float] = [0.0] * n_features
        self.bias = 0.0

    # -- inference ---------------------------------------------------------

    def logit(self, x: Sequence[float]) -> float:
        if len(x) != self.n_features:
            raise ValueError(
                "expected %d features, got %d" % (self.n_features, len(x))
            )
        total = self.bias
        for w, xi in zip(self.weights, x):
            total += w * float(xi)
        return total

    def predict_proba(self, x: Sequence[float]) -> float:
        return sigmoid(self.logit(x))

    def predict(self, x: Sequence[float], threshold: float = 0.5) -> int:
        return 1 if self.predict_proba(x) >= threshold else 0

    def predict_batch(self, X: Sequence[Sequence[float]]) -> List[int]:
        return [self.predict(row) for row in X]

    # -- training ----------------------------------------------------------

    def _check_data(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> None:
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of rows")
        if not X:
            raise ValueError("training data is empty")
        for row in X:
            if len(row) != self.n_features:
                raise ValueError(
                    "expected %d features, got %d" % (self.n_features, len(row))
                )
        for label in y:
            if label not in (0, 1):
                raise ValueError("labels must be 0 or 1, got %r" % (label,))

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "LogisticModel":
        self._check_data(X, y)
        n = float(len(X))
        for _ in range(self.epochs):
            grad_w = [0.0] * self.n_features
            grad_b = 0.0
            for row, label in zip(X, y):
                error = self.predict_proba(row) - label
                for j in range(self.n_features):
                    grad_w[j] += error * float(row[j])
                grad_b += error
            for j in range(self.n_features):
                penalty = self.l2 * self.weights[j]
                self.weights[j] -= self.learning_rate * (grad_w[j] / n + penalty)
            self.bias -= self.learning_rate * (grad_b / n)
        return self


class QuantizedLogistic:
    """The same decision boundary evaluated with integer arithmetic.

    Inputs and weights are quantized symmetrically to ``bits``-wide signed
    integers. The dot product runs on integers and only the final rescale plus
    sigmoid use floating point, which is where a fixed-point port would shift
    and look up instead.

    ``bias_int`` is expressed in accumulator units: one unit is
    ``weight_scale * input_scale`` of logit, because the bias is added inside
    the integer accumulation.
    """

    def __init__(
        self,
        weights_int: Sequence[int],
        bias_int: int,
        weight_scale: float,
        input_scale: float,
        bits: int = 8,
    ) -> None:
        if not weights_int:
            raise ValueError("weights_int must not be empty")
        if weight_scale <= 0.0 or input_scale <= 0.0:
            raise ValueError("scales must be positive")
        self.weights_int = [int(w) for w in weights_int]
        self.bias_int = int(bias_int)
        self.weight_scale = float(weight_scale)
        self.input_scale = float(input_scale)
        self.bits = bits

    @classmethod
    def from_model(
        cls,
        model: LogisticModel,
        X: Sequence[Sequence[float]],
        bits: int = 8,
    ) -> "QuantizedLogistic":
        """Calibrate scales from the trained weights and a calibration set."""
        if not X:
            raise ValueError("a calibration set is required")
        qmax = (1 << (bits - 1)) - 1
        weights_int, weight_scale = quantize_symmetric(model.weights, bits)
        max_abs_input = 0.0
        for row in X:
            if len(row) != model.n_features:
                raise ValueError(
                    "calibration row has %d features, model expects %d"
                    % (len(row), model.n_features)
                )
            for value in row:
                magnitude = abs(float(value))
                if magnitude > max_abs_input:
                    max_abs_input = magnitude
        input_scale = max_abs_input / qmax if max_abs_input > 0.0 else 1.0
        # The bias lives inside the integer accumulator, so it is expressed in
        # the same units as the dot product: one accumulator unit is
        # weight_scale * input_scale of logit.
        bias_int = int(round(model.bias / (weight_scale * input_scale)))
        return cls(weights_int, bias_int, weight_scale, input_scale, bits=bits)

    # -- inference ---------------------------------------------------------

    def quantize_input(self, x: Sequence[float]) -> List[int]:
        qmax = (1 << (self.bits - 1)) - 1
        qmin = -qmax - 1
        out = []
        for value in x:
            q = int(round(float(value) / self.input_scale))
            if q > qmax:
                q = qmax
            elif q < qmin:
                q = qmin
            out.append(q)
        return out

    def integer_dot(self, x_int: Sequence[int]) -> int:
        """Accumulate the integer dot product, bias included."""
        if len(x_int) != len(self.weights_int):
            raise ValueError(
                "expected %d features, got %d"
                % (len(self.weights_int), len(x_int))
            )
        total = self.bias_int
        for w, xi in zip(self.weights_int, x_int):
            total += w * int(xi)
        return total

    def logit_from_int(self, x_int: Sequence[int]) -> float:
        return self.integer_dot(x_int) * self.weight_scale * self.input_scale

    def logit(self, x: Sequence[float]) -> float:
        return self.logit_from_int(self.quantize_input(x))

    def predict_proba(self, x: Sequence[float]) -> float:
        return sigmoid(self.logit(x))

    def predict(self, x: Sequence[float], threshold: float = 0.5) -> int:
        return 1 if self.predict_proba(x) >= threshold else 0

    def predict_batch(self, X: Sequence[Sequence[float]]) -> List[int]:
        return [self.predict(row) for row in X]
