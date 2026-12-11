"""Structure-recovery metrics shared by discovery gates and the Phase 5 benchmark.

``directed_shd`` follows the standard structural Hamming distance: for each node
pair, a missing edge, an extra edge and a reversed edge each contribute 1. Diagonal
differences are counted as well. ``skeleton_shd`` ignores direction and is the right
comparison for CPDAG-producing algorithms (PC / GES).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _as_binary(matrix: np.ndarray) -> NDArray[np.int8]:
    array = np.asarray(matrix)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("metrics require a square adjacency matrix")
    binary: NDArray[np.int8] = (array != 0).astype(np.int8)
    return binary


def skeleton_shd(estimated: np.ndarray, truth: np.ndarray) -> int:
    """SHD on undirected skeletons; no penalty for reversed edges."""
    left, right = _as_binary(estimated), _as_binary(truth)
    left = np.maximum(left, left.T)
    right = np.maximum(right, right.T)
    return int(np.sum(np.triu(np.abs(left - right), 1) > 0))


def directed_shd(estimated: np.ndarray, truth: np.ndarray) -> int:
    """Standard SHD: insertions + deletions + reversals + diagonal errors."""
    left, right = _as_binary(estimated), _as_binary(truth)
    if left.shape != right.shape:
        raise ValueError("matrices must have identical shapes")

    total = int(np.sum(left != right))  # every insertion / deletion / diagonal error
    size = left.shape[0]
    reversed_pairs = 0
    for i in range(size):
        for j in range(i + 1, size):
            exact_reversal = (
                right[i, j] and left[j, i] and not right[j, i] and not left[i, j]
            ) or (right[j, i] and left[i, j] and not right[i, j] and not left[j, i])
            if exact_reversal:
                # One insertion + one deletion represent a single reversed edge.
                reversed_pairs += 1
    return total - reversed_pairs


def structural_f1(estimated: np.ndarray, truth: np.ndarray) -> float:
    """Directed-edge F1; returns 0.0 when either graph has no directed edges."""
    left = _as_binary(estimated)
    right = _as_binary(truth)
    predicted = set(map(tuple, np.argwhere(left > 0)))
    actual = set(map(tuple, np.argwhere(right > 0)))
    if not predicted or not actual:
        return 0.0
    overlap = len(predicted & actual)
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(actual)
    return 2.0 * precision * recall / (precision + recall)
