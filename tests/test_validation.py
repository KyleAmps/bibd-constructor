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
