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
