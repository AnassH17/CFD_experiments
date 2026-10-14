import numpy as np
import pytest

from cfd_python.advanced.fv import burgers_flux, upwind_flux


@pytest.mark.parametrize(
    ("left", "right", "value"),
    [(1, 2, 0.5), (-2, -1, 0.5), (-2, 1, 0), (2, -1, 2), (1, -2, 2), (2, -2, 2)],
)
def test_burgers_godunov_flux_selects_the_interface_state(left, right, value):
    assert burgers_flux(left, right) == pytest.approx(value)


def test_upwind_flux_changes_its_sampling_side_with_velocity_sign():
    left, right = np.array([2, 3]), np.array([4, 5])
    np.testing.assert_array_equal(upwind_flux(left, right, 2), [4, 6])
    np.testing.assert_array_equal(upwind_flux(left, right, -1), [-4, -5])


@pytest.mark.parametrize("limiter", ["minmod", "mc"])
def test_limited_reconstruction_keeps_face_values_between_neighbors(limiter):
    from cfd_python.advanced.fv import ghost_cells, reconstruct

    initial = np.array([1, 3, 4, 3, -1, -3, 0])
    padded = ghost_cells(initial, "periodic")
    left, right = reconstruct(padded, "periodic", limiter)
    lower = np.minimum(padded[:-1], padded[1:])
    upper = np.maximum(padded[:-1], padded[1:])
    for value in (left, right):
        assert np.all((value >= lower) & (value <= upper))
        assert value[0] == pytest.approx(value[-1])
