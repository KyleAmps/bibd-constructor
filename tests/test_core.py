import numpy as np
import pytest

from bibd import BIBDParameterError, BIBDConstructionError, create_bibd


def test_all_subsets_v4():
    design = create_bibd(np.array([1, 2, 3, 4]), k=2, lam=1)
    assert design.b == 6
    assert design.r == 3
    assert [tuple(block) for block in design.blocks] == [
        (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)
    ]


def test_label_preservation():
    design = create_bibd(np.array([10, 20, 30, 40]), k=2, lam=1)
    assert set(design.treatments.tolist()) == {10, 20, 30, 40}
    assert np.unique(design.blocks).tolist() == [10, 20, 30, 40]


def test_duplicate_labels_rejected():
    with pytest.raises(BIBDParameterError):
        create_bibd(np.array([1, 1, 2]), k=2, lam=1)


def test_invalid_k_and_lam():
    treatments = np.array([1, 2, 3, 4])
    with pytest.raises(BIBDParameterError):
        create_bibd(treatments, k=1, lam=1)
    with pytest.raises(BIBDParameterError):
        create_bibd(treatments, k=4, lam=1)
    with pytest.raises(BIBDParameterError):
        create_bibd(treatments, k=2, lam=0)
    with pytest.raises(BIBDParameterError):
        create_bibd(treatments, k=True, lam=1)


@pytest.mark.parametrize(
    ("treatments", "k", "lam"),
    [
        (np.array([1, 2, 3, 4, 5]), 3, 1),
        (np.array([1, 2, 3, 4]), 3, 3),
    ],
)
def test_nonintegral_b_or_r_rejected(treatments, k, lam):
    with pytest.raises(BIBDParameterError):
        create_bibd(treatments, k=k, lam=lam)


def test_unsupported_parameters_raise_construction_error():
    with pytest.raises(BIBDConstructionError):
        create_bibd(np.arange(16), k=6, lam=1)


def test_incidence_consistency():
    design = create_bibd(np.array([10, 20, 30, 40]), k=2, lam=1)
    reconstructed = np.zeros_like(design.incidence_matrix)
    treatment_index = {value: i for i, value in enumerate(design.treatments)}
    for column, block in enumerate(design.blocks):
        for label in block:
            reconstructed[treatment_index[label], column] = 1
    assert np.array_equal(design.incidence_matrix, reconstructed)
