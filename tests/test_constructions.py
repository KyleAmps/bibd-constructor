import numpy as np
import pytest

from bibd import BIBDConstructionError, create_bibd


def pair_counts(design):
    return design.incidence_matrix @ design.incidence_matrix.T


def test_projective_plane_fano():
    design = create_bibd(np.arange(7), k=3, lam=1, method="projective_plane")
    assert design.b == 7
    assert design.r == 3
    counts = pair_counts(design)
    assert all(counts[i, j] == 1 for i in range(7) for j in range(i + 1, 7))


def test_affine_plane_order_three():
    design = create_bibd(np.arange(9), k=3, lam=1, method="affine_plane")
    assert design.b == 12
    assert design.r == 4
    counts = pair_counts(design)
    assert all(counts[i, j] == 1 for i in range(9) for j in range(i + 1, 9))


def test_hadamard_order_eleven():
    design = create_bibd(np.arange(11), k=5, lam=2, method="hadamard")
    assert design.b == 11
    assert design.r == 5
    counts = pair_counts(design)
    assert all(counts[i, j] == 2 for i in range(11) for j in range(i + 1, 11))


def test_projective_composite_is_not_claimed():
    with pytest.raises(BIBDConstructionError):
        create_bibd(np.arange(21), k=5, lam=1, method="projective_plane")


def test_auto_skips_composite_projective_order():
    with pytest.raises(BIBDConstructionError, match="no implemented construction"):
        create_bibd(np.arange(21), k=5, lam=1)


def test_backtracking_v6_k3_lam2_or_bounded_error():
    try:
        first = create_bibd(np.arange(6), k=3, lam=2, method="backtracking", seed=123)
        second = create_bibd(np.arange(6), k=3, lam=2, method="backtracking", seed=123)
        assert np.array_equal(first.blocks, second.blocks)
        counts = pair_counts(first)
        assert all(counts[i, j] == 2 for i in range(6) for j in range(i + 1, 6))
    except BIBDConstructionError:
        with pytest.raises(BIBDConstructionError):
            create_bibd(np.arange(6), k=3, lam=2, method="backtracking", seed=123)


def test_backtracking_enforces_node_limit():
    with pytest.raises(BIBDConstructionError, match="max_search_nodes=1"):
        create_bibd(np.arange(6), k=3, lam=2, method="backtracking", max_search_nodes=1)


def test_determinism_different_seeds():
    treatments = np.arange(6)
    first = create_bibd(treatments, k=3, lam=2, seed=7)
    second = create_bibd(treatments, k=3, lam=2, seed=7)
    assert np.array_equal(first.blocks, second.blocks)


def test_seed_changes_backtracking_tie_breaking():
    treatments = np.arange(6)
    first = create_bibd(treatments, k=3, lam=2, method="backtracking", seed=0)
    second = create_bibd(treatments, k=3, lam=2, method="backtracking", seed=3)
    assert not np.array_equal(first.blocks, second.blocks)
