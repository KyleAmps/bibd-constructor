from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .exceptions import BIBDConstructionError, BIBDParameterError
from .constructions import (
    affine_plane,
    all_subsets,
    backtracking,
    hadamard,
    is_prime,
    projective_plane,
)
from .validation import validate_bibd


@dataclass(frozen=True)
class BIBD:
    treatments: np.ndarray
    blocks: np.ndarray
    incidence_matrix: np.ndarray
    v: int
    k: int
    lam: int
    b: int
    r: int
    method: str

    def __post_init__(self) -> None:
        for field_name in ("treatments", "blocks", "incidence_matrix"):
            value = getattr(self, field_name)
            if isinstance(value, np.ndarray):
                immutable_copy = value.copy()
                immutable_copy.setflags(write=False)
                object.__setattr__(self, field_name, immutable_copy)


def _same_label(left: np.ndarray, right: np.ndarray) -> bool:
    return np.array_equal(np.asarray(left), np.asarray(right))


def create_bibd(
    treatments: np.ndarray,
    *,
    k: int,
    lam: int,
    method: str = "auto",
    seed: int | None = None,
    max_search_nodes: int = 200_000,
    validate: bool = True,
) -> BIBD:
    try:
        labels = np.asarray(treatments)
    except Exception as exc:
        raise BIBDParameterError("treatments could not be converted with np.asarray") from exc
    if labels.ndim != 1:
        raise BIBDParameterError("treatments must be a 1-D NumPy array")
    v = len(labels)
    if v < 3:
        raise BIBDParameterError("treatments must contain at least 3 labels")
    for i in range(v):
        for j in range(i):
            if _same_label(labels[i], labels[j]):
                raise BIBDParameterError("treatments must contain unique labels; duplicate labels are not allowed")

    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise BIBDParameterError("k must be an integer")
    k = int(k)
    if isinstance(lam, bool) or not isinstance(lam, (int, np.integer)):
        raise BIBDParameterError("lam must be an integer")
    lam = int(lam)
    if k < 2:
        raise BIBDParameterError("k must satisfy k >= 2")
    if k >= v:
        raise BIBDParameterError("k must satisfy k < v")
    if lam < 1:
        raise BIBDParameterError("lam must satisfy lam >= 1")
    if isinstance(max_search_nodes, bool) or not isinstance(max_search_nodes, (int, np.integer)):
        raise BIBDParameterError("max_search_nodes must be an integer")
    max_search_nodes = int(max_search_nodes)
    if max_search_nodes < 1:
        raise BIBDParameterError("max_search_nodes must be at least 1")

    b_numerator = lam * v * (v - 1)
    b_denominator = k * (k - 1)
    if b_numerator % b_denominator != 0:
        raise BIBDParameterError(
            "BIBD divisibility failure for b: "
            f"b = lam*v*(v-1)/(k*(k-1)) = {b_numerator}/{b_denominator} is not an integer"
        )
    b = b_numerator // b_denominator

    r_numerator = lam * (v - 1)
    r_denominator = k - 1
    if r_numerator % r_denominator != 0:
        raise BIBDParameterError(
            "BIBD divisibility failure for r: "
            f"r = lam*(v-1)/(k-1) = {r_numerator}/{r_denominator} is not an integer"
        )
    r = r_numerator // r_denominator

    allowed = {"auto", "all_subsets", "projective_plane", "affine_plane", "hadamard", "backtracking"}
    if method not in allowed:
        raise BIBDConstructionError(
            f"Unknown construction method {method!r}; choose one of {sorted(allowed)}"
        )

    design = None
    if method == "all_subsets":
        design = all_subsets(labels, k, lam, "all_subsets")
    elif method == "projective_plane":
        design = projective_plane(labels, k, lam, "projective_plane")
    elif method == "affine_plane":
        design = affine_plane(labels, k, lam, "affine_plane")
    elif method == "hadamard":
        design = hadamard(labels, k, lam, "hadamard")
    elif method == "backtracking":
        design = backtracking(labels, k, lam, seed, max_search_nodes, "backtracking")
    else:
        if lam == math.comb(v - 2, k - 2):
            design = all_subsets(labels, k, lam, "all_subsets")

        if design is None:
            q = None
            for candidate in range(2, math.isqrt(v) + 2):
                if candidate * candidate + candidate + 1 == v:
                    q = candidate
                    break
            if q is not None and is_prime(q) and k == q + 1 and lam == 1:
                design = projective_plane(labels, k, lam, "projective_plane")

        if design is None:
            q = math.isqrt(v)
            if q * q == v and is_prime(q) and k == q and lam == 1:
                design = affine_plane(labels, k, lam, "affine_plane")

        if design is None:
            q = v
            if q >= 7 and q % 4 == 3 and is_prime(q) and k == (q - 1) // 2 and lam == (q - 3) // 4:
                design = hadamard(labels, k, lam, "hadamard")

        if design is None:
            backtracking_failure = None
            if v <= 15 and b <= 200:
                try:
                    design = backtracking(labels, k, lam, seed, max_search_nodes, "backtracking")
                except BIBDConstructionError as exc:
                    backtracking_failure = str(exc)

        if design is None:
            detail = f" Backtracking: {backtracking_failure}." if backtracking_failure else ""
            raise BIBDConstructionError(
                "The necessary conditions are satisfied, but this package has no implemented "
                f"construction for the requested parameters.{detail}"
            )

    if validate:
        validate_bibd(design)
    return design
