from __future__ import annotations

import itertools
import math
import random

import numpy as np

from .exceptions import BIBDConstructionError


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    for divisor in range(3, math.isqrt(n) + 1, 2):
        if n % divisor == 0:
            return False
    return True


def all_subsets(treatments: np.ndarray, k: int, lam: int, method: str = "all_subsets"):
    from .core import BIBD

    v = len(treatments)
    if lam != math.comb(v - 2, k - 2):
        raise BIBDConstructionError("all_subsets is only applicable when lam == comb(v - 2, k - 2)")
    block_indices = list(itertools.combinations(range(v), k))
    blocks = np.stack([treatments[list(indices)] for indices in block_indices]).astype(treatments.dtype, copy=False)
    b = len(block_indices)
    r = lam * (v - 1) // (k - 1)
    incidence = np.zeros((v, b), dtype=np.int64)
    for column, indices in enumerate(block_indices):
        incidence[list(indices), column] = 1
    return BIBD(treatments, blocks, incidence, v, k, lam, b, r, method)


def projective_plane(treatments: np.ndarray, k: int, lam: int, method: str = "projective_plane"):
    from .core import BIBD

    v = len(treatments)
    q = None
    for candidate in range(2, math.isqrt(v) + 2):
        if candidate * candidate + candidate + 1 == v:
            q = candidate
            break
    if q is None or k != q + 1 or lam != 1:
        raise BIBDConstructionError("Parameters do not match a prime-order projective plane")
    if not is_prime(q):
        raise BIBDConstructionError(f"Parameters match a projective plane of order {q}, but {q} is not prime")

    def normalized_vectors():
        vectors = []
        seen = set()
        for a in range(q):
            for c in range(q):
                for d in range(q):
                    if a == 0 and c == 0 and d == 0:
                        continue
                    vector = [a, c, d]
                    for value in vector:
                        if value != 0:
                            inverse = pow(value, -1, q)
                            vector = [(component * inverse) % q for component in vector]
                            break
                    key = tuple(vector)
                    if key not in seen:
                        seen.add(key)
                        vectors.append(key)
        return vectors

    points = normalized_vectors()
    covectors = normalized_vectors()
    block_indices = []
    for covector in covectors:
        indices = tuple(
            i for i, point in enumerate(points)
            if sum(a * b for a, b in zip(covector, point)) % q == 0
        )
        block_indices.append(indices)

    unique_blocks = list(dict.fromkeys(block_indices))
    if len(unique_blocks) != v:
        raise BIBDConstructionError("Projective-plane construction produced an unexpected number of blocks")
    blocks = np.stack([treatments[list(indices)] for indices in unique_blocks]).astype(treatments.dtype, copy=False)
    b = v
    r = k
    incidence = np.zeros((v, b), dtype=np.int64)
    for column, indices in enumerate(unique_blocks):
        incidence[list(indices), column] = 1
    return BIBD(treatments, blocks, incidence, v, k, lam, b, r, method)


def affine_plane(treatments: np.ndarray, k: int, lam: int, method: str = "affine_plane"):
    from .core import BIBD

    v = len(treatments)
    q = math.isqrt(v)
    if q * q != v or k != q or lam != 1:
        raise BIBDConstructionError("Parameters do not match a prime-order affine plane")
    if not is_prime(q):
        raise BIBDConstructionError(f"Parameters match an affine plane of order {q}, but {q} is not prime")

    block_indices = []
    for slope in range(q):
        for intercept in range(q):
            block_indices.append(tuple(y * q + x for x in range(q) for y in [((slope * x + intercept) % q)]))
    for x_value in range(q):
        block_indices.append(tuple(y * q + x_value for y in range(q)))

    blocks = np.stack([treatments[list(indices)] for indices in block_indices]).astype(treatments.dtype, copy=False)
    b = q * q + q
    r = q + 1
    incidence = np.zeros((v, b), dtype=np.int64)
    for column, indices in enumerate(block_indices):
        incidence[list(indices), column] = 1
    return BIBD(treatments, blocks, incidence, v, k, lam, b, r, method)


def hadamard(treatments: np.ndarray, k: int, lam: int, method: str = "hadamard"):
    from .core import BIBD

    v = len(treatments)
    q = v
    if q < 7 or q % 4 != 3 or k != (q - 1) // 2 or lam != (q - 3) // 4:
        raise BIBDConstructionError("Parameters do not match a Paley type-I Hadamard design")
    if not is_prime(q):
        raise BIBDConstructionError(f"Parameters match a Hadamard design of order {q}, but {q} is not prime")

    def legendre(x: int) -> int:
        if x % q == 0:
            return 0
        return 1 if pow(x % q, (q - 1) // 2, q) == 1 else -1

    core = np.empty((q, q), dtype=np.int64)
    for i in range(q):
        for j in range(q):
            core[i, j] = -1 if i == j else legendre(j - i)

    H = np.empty((q + 1, q + 1), dtype=np.int64)
    H[0, 0] = 1
    H[0, 1:] = 1
    H[1:, 0] = 1
    H[1:, 1:] = core

    if not np.array_equal(H @ H.T, (q + 1) * np.eye(q + 1, dtype=np.int64)):
        raise BIBDConstructionError("Constructed matrix failed the Hadamard condition")

    incidence = (H[1:, 1:] == 1).astype(np.int64)
    block_indices = [
        tuple(np.flatnonzero(incidence[:, column]).tolist())
        for column in range(q)
    ]
    blocks = np.stack([treatments[list(indices)] for indices in block_indices]).astype(treatments.dtype, copy=False)
    b = q
    r = k
    return BIBD(treatments, blocks, incidence, v, k, lam, b, r, method)


def backtracking(
    treatments: np.ndarray,
    k: int,
    lam: int,
    seed: int | None,
    max_search_nodes: int,
    method: str = "backtracking",
):
    from .core import BIBD

    v = len(treatments)
    r = lam * (v - 1) // (k - 1)
    b = lam * v * (v - 1) // (k * (k - 1))
    if v > 15 or b > 200:
        raise BIBDConstructionError(
            "Backtracking is disabled for this design; conservative limits are v <= 15 and b <= 200"
        )

    candidates = list(itertools.combinations(range(v), k))
    pair_list = list(itertools.combinations(range(v), 2))
    pair_index = {pair: i for i, pair in enumerate(pair_list)}
    candidate_pairs = []
    for candidate in candidates:
        candidate_pairs.append(tuple(pair_index[pair] for pair in itertools.combinations(candidate, 2)))

    rng = random.Random(seed)
    order = list(range(len(candidates)))
    rng.shuffle(order)
    candidate_rank = {candidate_number: rank for rank, candidate_number in enumerate(order)}

    pair_coverage = [0] * len(pair_list)
    point_degree = [0] * v
    chosen = []
    nodes = 0
    exhausted = False
    selected_candidate_mask = [False] * len(candidates)

    def search(start_index: int) -> list[int] | None:
        nonlocal nodes, exhausted
        if nodes >= max_search_nodes:
            exhausted = True
            return None
        nodes += 1
        if len(chosen) == b:
            if all(value == lam for value in pair_coverage) and all(degree == r for degree in point_degree):
                return list(chosen)
            return None

        feasible = []
        for candidate_number in order:
            if candidate_number < start_index:
                continue
            if selected_candidate_mask[candidate_number]:
                continue
            candidate = candidates[candidate_number]
            if any(pair_coverage[pair_index[pair]] >= lam for pair in itertools.combinations(candidate, 2)):
                continue
            if any(point_degree[point] >= r for point in candidate):
                continue
            gain = sum(pair_coverage[pair] == lam - 1 for pair in candidate_pairs[candidate_number])
            feasible.append((gain, candidate_number))
        if not feasible:
            return None

        point_options = [0] * v
        pair_options = [0] * len(pair_list)
        for _, candidate_number in feasible:
            for point in candidates[candidate_number]:
                point_options[point] += 1
            for pair in candidate_pairs[candidate_number]:
                pair_options[pair] += 1

        remaining_blocks = b - len(chosen)
        if any(r - point_degree[point] > min(remaining_blocks, point_options[point]) for point in range(v)):
            return None
        if any(lam - coverage > min(remaining_blocks, pair_options[pair])
               for pair, coverage in enumerate(pair_coverage)):
            return None

        feasible.sort(key=lambda item: (-item[0], candidate_rank[item[1]]))
        for _, candidate_number in feasible:
            if exhausted:
                return None
            candidate = candidates[candidate_number]
            chosen.append(candidate_number)
            selected_candidate_mask[candidate_number] = True
            for point in candidate:
                point_degree[point] += 1
            for pair in candidate_pairs[candidate_number]:
                pair_coverage[pair] += 1

            result = search(candidate_number + 1)
            if result is not None:
                return result

            for pair in candidate_pairs[candidate_number]:
                pair_coverage[pair] -= 1
            for point in candidate:
                point_degree[point] -= 1
            selected_candidate_mask[candidate_number] = False
            chosen.pop()
            if exhausted:
                return None
        return None

    found = search(0)
    if found is None:
        raise BIBDConstructionError(
            f"Backtracking {'reached' if exhausted else 'exhausted'} after {nodes} search nodes "
            f"(max_search_nodes={max_search_nodes}) without finding a valid design"
        )

    block_indices = [candidates[index] for index in found]
    blocks = np.stack([treatments[list(indices)] for indices in block_indices]).astype(treatments.dtype, copy=False)
    incidence = np.zeros((v, b), dtype=np.int64)
    for column, indices in enumerate(block_indices):
        incidence[list(indices), column] = 1
    return BIBD(treatments, blocks, incidence, v, k, lam, b, r, method)
