# bibd-constructor

`bibd-constructor` constructs balanced incomplete block designs (BIBDs) from a NumPy treatment vector. A BIBD(v, k, lambda) is a collection of k-element blocks over v treatments such that every treatment occurs in exactly r blocks and every pair of distinct treatments occurs together in exactly lambda blocks.

The necessary parameters are:

- `b = lambda * v * (v - 1) / (k * (k - 1))`
- `r = lambda * (v - 1) / (k - 1)`

Both `b` and `r` must be integers.

## API

```python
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
```

Minimal example:

```python
import numpy as np
from bibd import create_bibd

treatments = np.array([101, 102, 103, 104, 105, 106, 107])
design = create_bibd(treatments, k=3, lam=1)
print(design.blocks.shape)  # (7, 3)
```

## Supported methods

| Method | Parameter restrictions |
|---|---|
| `all_subsets` | `lam == comb(v - 2, k - 2)` |
| `projective_plane` | `v = q^2 + q + 1`, `k = q + 1`, `lam = 1`, where q is prime |
| `affine_plane` | `v = q^2`, `k = q`, `lam = 1`, where q is prime |
| `hadamard` | `v = q`, `k = (q - 1)/2`, `lam = (q - 3)/4`, where q is prime and q >= 7, q % 4 = 3 |
| `backtracking` | Small simple designs only: v <= 15 and b <= 200 |

The `auto` method tries these constructions in the order shown: all subsets, projective plane, affine plane, Hadamard, then bounded backtracking.

Necessary conditions are not sufficient, and this package implements only a finite set of exact constructions plus a bounded small-design search. It does not implement Wilson's existence theorem or a general solver. When no implemented construction applies, `create_bibd` raises `BIBDConstructionError`.

The package returns simple BIBDs by default and does not support repeated blocks.

The initial version supports finite fields over prime order only. Prime-power finite fields are not supported.

## Installation

```bash
python -m pip install -e ".[test]"
python -m pytest
```

## References

- Thomas Beth, Dieter Jungnickel, and Hanfried Lenz, *Design Theory*.
- Charles J. Colbourn and Jeffrey H. Dinitz, *Handbook of Combinatorial Designs*.
