import math
import random

import pytest

from tinyml_logistic import LogisticModel, QuantizedLogistic, sigmoid
from tinyml_logistic.metrics import accuracy, confusion_counts, log_loss


def separable_data(seed=7, per_class=40):
    """Two well separated clusters, so training has a clear answer."""
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(per_class):
        X.append([rng.gauss(0.0, 0.5), rng.gauss(0.0, 0.5)])
        y.append(0)
        X.append([rng.gauss(3.0, 0.5), rng.gauss(3.0, 0.5)])
        y.append(1)
    return X, y


def test_sigmoid_is_bounded_and_centred():
    assert sigmoid(0.0) == pytest.approx(0.5)
    assert sigmoid(1000.0) == 1.0
    assert sigmoid(-1000.0) == 0.0
    assert 0.0 < sigmoid(-3.0) < 0.5 < sigmoid(3.0) < 1.0


def test_feature_count_mismatch_is_rejected():
    model = LogisticModel(n_features=2)
    with pytest.raises(ValueError):
        model.predict([1.0, 2.0, 3.0])


def test_non_binary_labels_are_rejected():
    model = LogisticModel(n_features=1)
    with pytest.raises(ValueError):
        model.fit([[0.0], [1.0]], [0, 2])


def test_untrained_model_predicts_the_majority_class():
    model = LogisticModel(n_features=2)
    assert model.predict_proba([1.0, 1.0]) == pytest.approx(0.5)
    assert model.predict([1.0, 1.0]) == 1


def test_training_separates_two_clusters():
    X, y = separable_data()
    model = LogisticModel(n_features=2, learning_rate=0.5, epochs=600).fit(X, y)
    predicted = model.predict_batch(X)
    assert accuracy(y, predicted) == 1.0
    assert model.weights[0] > 0.0 and model.weights[1] > 0.0


def test_training_is_deterministic():
    X, y = separable_data(seed=11)
    first = LogisticModel(n_features=2, learning_rate=0.5, epochs=200).fit(X, y)
    second = LogisticModel(n_features=2, learning_rate=0.5, epochs=200).fit(X, y)
    assert first.weights == second.weights
    assert first.bias == second.bias


def test_l2_penalty_shrinks_the_weights():
    X, y = separable_data(seed=3)
    plain = LogisticModel(n_features=2, learning_rate=0.5, epochs=300).fit(X, y)
    regularized = LogisticModel(
        n_features=2, learning_rate=0.5, epochs=300, l2=0.01
    ).fit(X, y)
    assert sum(abs(w) for w in regularized.weights) < sum(abs(w) for w in plain.weights)


def test_quantized_model_tracks_the_float_model():
    X, y = separable_data(seed=5)
    model = LogisticModel(n_features=2, learning_rate=0.5, epochs=600).fit(X, y)
    quantized = QuantizedLogistic.from_model(model, X, bits=8)
    float_pred = model.predict_batch(X)
    int_pred = quantized.predict_batch(X)
    assert accuracy(float_pred, int_pred) >= 0.95
    for row in X[:20]:
        assert abs(model.predict_proba(row) - quantized.predict_proba(row)) < 0.05


def test_quantized_inputs_are_clipped_to_the_representable_range():
    X, y = separable_data(seed=5)
    model = LogisticModel(n_features=2, learning_rate=0.5, epochs=200).fit(X, y)
    quantized = QuantizedLogistic.from_model(model, X, bits=8)
    q = quantized.quantize_input([1e6, -1e6])
    assert max(q) == 127
    assert min(q) == -128


def test_quantized_model_rejects_wrong_width():
    model = LogisticModel(n_features=2, learning_rate=0.5, epochs=100)
    quantized = QuantizedLogistic.from_model(model, [[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError):
        quantized.predict([1.0, 2.0, 3.0])


def test_metrics_on_a_known_confusion_matrix():
    y_true = [1, 1, 0, 0, 1]
    y_pred = [1, 0, 0, 1, 1]
    counts = confusion_counts(y_true, y_pred)
    assert counts == {"tn": 1, "fp": 1, "fn": 1, "tp": 2}
    assert accuracy(y_true, y_pred) == pytest.approx(0.6)


def test_log_loss_of_a_confident_correct_prediction_is_small():
    assert log_loss([1, 0], [0.99, 0.01]) < 0.02
    assert log_loss([1, 0], [0.5, 0.5]) == pytest.approx(math.log(2))
