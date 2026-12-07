"""Logistic regression with an int8 fixed-point inference path.

Pure Python, no runtime dependencies. Intended for small classification
tasks on microcontrollers where a full ML runtime is too large.
"""

from .model import LogisticModel, QuantizedLogistic, sigmoid
from .quantize import accumulator_bits, dequantize, quantize_symmetric

__all__ = [
    "LogisticModel",
    "QuantizedLogistic",
    "sigmoid",
    "quantize_symmetric",
    "dequantize",
    "accumulator_bits",
]

__version__ = "0.1.0"
