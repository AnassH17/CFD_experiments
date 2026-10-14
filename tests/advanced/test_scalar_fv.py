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


def test_muscl_reduces_smooth_transport_error_under_refinement():
    from cfd_python.advanced.grid import LineGrid, cell_averages
    from cfd_python.advanced.scalar import advection

    def errors(n):
        grid = LineGrid(n)
        initial = cell_averages(grid, lambda x: np.sin(2 * np.pi * x))
        exact = cell_averages(grid, lambda x: np.sin(2 * np.pi * (x + 0.2)))
        def error(limiter):
            result = advection(grid, initial, 0.2, speed=-1, limiter=limiter).values
            return np.mean(np.abs(result - exact))
        return error("constant"), error("mc")

    coarse = errors(64)
    fine = errors(128)
    assert fine[0] / coarse[0] == pytest.approx(0.5, abs=0.04)
    assert fine[1] / coarse[1] < 0.38
    assert fine[1] < fine[0] / 5


def test_godunov_burgers_preserves_mass_and_front_speed():
    from cfd_python.advanced.grid import LineGrid
    from cfd_python.advanced.scalar import burgers

    grid = LineGrid(300)
    x = grid.centers
    initial = ((x >= 0.2) & (x < 0.5)).astype(float)
    result = burgers(grid, initial, 0.2).values
    assert grid.dx * (result.sum() - initial.sum()) == pytest.approx(0, abs=1e-14)
    assert result.min() >= -1e-14 and result.max() <= 1 + 1e-14
    assert x[np.flatnonzero((x > 0.5) & (result < 0.5))[0]] == pytest.approx(0.6, abs=0.006)
