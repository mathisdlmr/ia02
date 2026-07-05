import numpy as np
import pytest

from ia02.symmetry import D4_GROUP, IDENTITY, canonical_form, inverse_of


@pytest.mark.parametrize("n", [3, 4, 5])
@pytest.mark.parametrize("sym", D4_GROUP, ids=lambda s: s.name)
def test_coord_fn_matches_array_fn(sym, n: int) -> None:
    grid = np.arange(n * n, dtype=np.int32).reshape(n, n)
    transformed = sym.array_fn(grid)
    for r in range(n):
        for c in range(n):
            rp, cp = sym.coord_fn((r, c), n)
            assert transformed[rp, cp] == grid[r, c]


@pytest.mark.parametrize("sym", D4_GROUP, ids=lambda s: s.name)
def test_inverse_undoes_transform(sym) -> None:
    n = 4
    grid = np.arange(n * n, dtype=np.int32).reshape(n, n)
    inverse = inverse_of(sym)
    round_trip = inverse.array_fn(sym.array_fn(grid))
    assert np.array_equal(round_trip, grid)
    for r in range(n):
        for c in range(n):
            assert inverse.coord_fn(sym.coord_fn((r, c), n), n) == (r, c)


def test_identity_is_a_noop() -> None:
    grid = np.arange(9).reshape(3, 3)
    assert np.array_equal(IDENTITY.array_fn(grid), grid)
    assert IDENTITY.coord_fn((1, 2), 3) == (1, 2)


@pytest.mark.parametrize("sym", D4_GROUP, ids=lambda s: s.name)
def test_canonical_form_is_invariant_under_all_symmetries(sym) -> None:
    n = 4
    grid = np.arange(n * n, dtype=np.int32).reshape(n, n)
    baseline, _ = canonical_form(grid)
    transformed, _ = canonical_form(sym.array_fn(grid))
    assert np.array_equal(baseline, transformed)


def test_canonical_form_distinguishes_non_symmetric_grids() -> None:
    a = np.array([[1, 0], [0, 0]], dtype=np.int8)
    b = np.array([[0, 1], [1, 1]], dtype=np.int8)
    canon_a, _ = canonical_form(a)
    canon_b, _ = canonical_form(b)
    assert not np.array_equal(canon_a, canon_b)
