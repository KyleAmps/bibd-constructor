import dataclasses
import numpy as np
import pytest

from bibd import BIBDConstructionError, create_bibd, validate_bibd


def test_validator_accepts_valid_design():
    design = create_bibd(np.array([10, 20, 30, 40]), k=2, lam=1)
    validate_bibd(design)


def test_validator_rejects_malformed_design():
    design = create_bibd(np.array([10, 20, 30, 40]), k=2, lam=1)
    bad_blocks = np.array([[10, 20], [10, 20]], dtype=design.blocks.dtype)
    bad = dataclasses.replace(design, blocks=bad_blocks)
    with pytest.raises(BIBDConstructionError):
        validate_bibd(bad)


def test_validator_rejects_non_array_incidence():
    design = create_bibd(np.array([10, 20, 30, 40]), k=2, lam=1)
    bad = dataclasses.replace(design, incidence_matrix=design.incidence_matrix.tolist())
    with pytest.raises(BIBDConstructionError, match="incidence_matrix must be a NumPy array"):
        validate_bibd(bad)


def test_returned_arrays_are_read_only_without_freezing_input():
    treatments = np.array([10, 20, 30, 40])
    design = create_bibd(treatments, k=2, lam=1)
    assert treatments.flags.writeable
    for array in (design.treatments, design.blocks, design.incidence_matrix):
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.flat[0] = 999
