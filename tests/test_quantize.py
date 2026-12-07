import pytest

from tinyml_logistic.quantize import (
    accumulator_bits,
    dequantize,
    quantize_symmetric,
)


def test_round_trip_error_is_bounded_by_half_scale():
    values = [-3.2, -1.0, -0.25, 0.0, 0.5, 1.75, 3.1]
    q, scale = quantize_symmetric(values, bits=8)
    recovered = dequantize(q, scale)
    for original, approx in zip(values, recovered):
        assert abs(original - approx) <= scale / 2.0 + 1e-12


def test_values_stay_inside_the_int8_range():
    values = [0.0, 0.1, -0.1, 12.0, -12.0]
    q, scale = quantize_symmetric(values, bits=8)
    assert max(q) <= 127
    assert min(q) >= -128
    assert max(abs(v) for v in values) == pytest.approx(max(abs(v) for v in q) * scale)


def test_all_zero_tensor_gets_unit_scale():
    q, scale = quantize_symmetric([0.0, 0.0, 0.0], bits=8)
    assert q == [0, 0, 0]
    assert scale == 1.0


def test_larger_tensors_keep_more_precision():
    values = [0.0, 0.05, -0.05, 2.5]
    _, scale8 = quantize_symmetric(values, bits=8)
    _, scale12 = quantize_symmetric(values, bits=12)
    assert scale12 < scale8


def test_bad_bit_width_is_rejected():
    with pytest.raises(ValueError):
        quantize_symmetric([1.0], bits=1)


def test_accumulator_bits_grows_with_term_count():
    assert accumulator_bits(1, bits=8) == 16
    assert accumulator_bits(64, bits=8) == 22
    assert accumulator_bits(64, bits=8) > accumulator_bits(8, bits=8)
    with pytest.raises(ValueError):
        accumulator_bits(0, bits=8)
