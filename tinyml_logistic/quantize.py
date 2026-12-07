"""Symmetric per-tensor quantization helpers.

Everything here is plain arithmetic so the same rules can be re-implemented
in C on the target device without a floating point unit.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple


def _qmax(bits: int) -> int:
    if bits < 2:
        raise ValueError("bits must be >= 2")
    return (1 << (bits - 1)) - 1


def quantize_symmetric(values: Sequence[float], bits: int = 8) -> Tuple[List[int], float]:
    """Quantize a list of floats to signed integers plus one scale factor.

    Returns ``(q, scale)`` where ``q[i] * scale`` approximates ``values[i]``.
    All values share one scale, so the largest magnitude in the tensor sets it.
    """
    qmax = _qmax(bits)
    max_abs = max((abs(float(v)) for v in values), default=0.0)
    scale = max_abs / qmax if max_abs > 0.0 else 1.0
    qmin = -qmax - 1
    out = []
    for v in values:
        q = int(round(float(v) / scale))
        if q > qmax:
            q = qmax
        elif q < qmin:
            q = qmin
        out.append(q)
    return out, scale


def dequantize(values: Sequence[int], scale: float) -> List[float]:
    """Inverse of :func:`quantize_symmetric` for the value axis only."""
    return [int(v) * scale for v in values]


def accumulator_bits(n_terms: int, bits: int = 8) -> int:
    """Bits needed for the worst-case dot product of two ``bits``-wide vectors.

    A plain sum of ``n_terms`` products of two signed ``bits`` values fits in
    this many bits. On a 32-bit MCU that tells you whether an int32
    accumulator is wide enough for a given feature count.
    """
    if n_terms < 1:
        raise ValueError("n_terms must be >= 1")
    _qmax(bits)  # validates bits
    max_term = (1 << (bits - 1)) * (1 << (bits - 1))
    worst = max_term * n_terms
    return int(worst).bit_length() + 1
