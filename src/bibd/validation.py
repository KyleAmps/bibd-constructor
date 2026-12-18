from __future__ import annotations

import numpy as np

from .exceptions import BIBDConstructionError


def validate_bibd(design: object) -> None:
    try:
        treatments = design.treatments
        blocks = design.blocks
        incidence = design.incidence_matrix
        v, k, lam, b, r = design.v, design.k, design.lam, design.b, design.r
    except AttributeError as exc:
        raise BIBDConstructionError("Invalid design: missing BIBD fields") from exc

    if not isinstance(treatments, np.ndarray) or not isinstance(blocks, np.ndarray):
        raise BIBDConstructionError("Invalid design: treatments and blocks must be NumPy arrays")
    if not isinstance(incidence, np.ndarray):
        raise BIBDConstructionError("Invalid design: incidence_matrix must be a NumPy array")
    integer_fields = {"v": v, "k": k, "lam": lam, "b": b, "r": r}
    for name, value in integer_fields.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise BIBDConstructionError(f"Invalid design: {name} must be an integer")
    if v != len(treatments):
        raise BIBDConstructionError("Invalid design: v must match the number of treatments")
    if v < 3 or not 2 <= k < v or lam < 1:
        raise BIBDConstructionError("Invalid design: invalid BIBD parameters")
    if lam * v * (v - 1) != b * k * (k - 1):
        raise BIBDConstructionError("Invalid design: b is inconsistent with the BIBD parameter equation")
    if lam * (v - 1) != r * (k - 1):
        raise BIBDConstructionError("Invalid design: r is inconsistent with the BIBD parameter equation")
    if treatments.ndim != 1:
        raise BIBDConstructionError("Invalid design: treatments must be one-dimensional")
    if blocks.shape != (b, k):
        raise BIBDConstructionError(
            f"Invalid design: blocks.shape is {blocks.shape}, expected ({b}, {k})"
        )
    if incidence.shape != (v, b):
        raise BIBDConstructionError(
            f"Invalid design: incidence_matrix.shape is {incidence.shape}, expected ({v}, {b})"
        )
    if incidence.dtype.kind not in "iu":
        raise BIBDConstructionError("Invalid design: incidence_matrix must contain integers")
    if np.any((incidence != 0) & (incidence != 1)):
        raise BIBDConstructionError("Invalid design: incidence_matrix is not 0/1")
    if blocks.dtype != treatments.dtype:
        raise BIBDConstructionError("Invalid design: blocks dtype must match treatments dtype")

    index_by_position = []
    for label in treatments:
        index_by_position.append(label)

    block_indices = []
    seen_blocks = set()
    for block in blocks:
        indices = []
        for label in block:
            matches = [
                i for i, treatment in enumerate(index_by_position)
                if np.array_equal(np.asarray(treatment), np.asarray(label))
            ]
            if len(matches) != 1:
                raise BIBDConstructionError("Invalid design: block contains an unknown treatment")
            indices.append(matches[0])
        if len(set(indices)) != k:
            raise BIBDConstructionError("Invalid design: a block contains duplicate treatments")
        key = tuple(sorted(indices))
        if key in seen_blocks:
            raise BIBDConstructionError("Invalid design: duplicate blocks are not allowed")
        seen_blocks.add(key)
        block_indices.append(key)

    if len(block_indices) != b:
        raise BIBDConstructionError("Invalid design: wrong number of blocks")

    incidence_from_blocks = np.zeros((v, b), dtype=np.int64)
    for column, indices in enumerate(block_indices):
        incidence_from_blocks[list(indices), column] = 1
    if not np.array_equal(incidence, incidence_from_blocks):
        raise BIBDConstructionError("Invalid design: incidence_matrix is inconsistent with blocks")

    column_sums = incidence.sum(axis=0)
    row_sums = incidence.sum(axis=1)
    if not np.all(column_sums == k):
        raise BIBDConstructionError("Invalid design: every block must contain k treatments")
    if not np.all(row_sums == r):
        raise BIBDConstructionError("Invalid design: every treatment must occur r times")

    for i in range(v):
        for j in range(i + 1, v):
            concurrence = int(np.sum(incidence[i] * incidence[j]))
            if concurrence != lam:
                raise BIBDConstructionError(
                    f"Invalid design: treatments {i} and {j} occur together {concurrence} times, expected {lam}"
                )
