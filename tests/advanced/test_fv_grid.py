import numpy as np
import pytest

from cfd_python.advanced.grid import LineGrid, cell_averages


def test_quadrature_recovers_exact_cubic_cell_averages_on_offset_grid():
    grid = LineGrid(13, -2, 1)
    integral = np.diff(grid.faces**4) / 4
    np.testing.assert_allclose(cell_averages(grid, lambda x: x**3), integral / grid.dx)
    np.testing.assert_allclose(cell_averages(grid, lambda x: 2), 2)


@pytest.mark.parametrize("args", [(True,), (2,), (5, 1, 0), (5, -np.inf, 2)])
def test_line_grid_rejects_invalid_domains(args):
    with pytest.raises(ValueError):
        LineGrid(*args)


def test_periodic_flux_difference_preserves_the_global_balance():
    from cfd_python.advanced.fv import flux_divergence, ghost_cells

    state = np.array([3, -1, 2, 4])
    periodic = ghost_cells(state, "periodic")
    flux = periodic[:-1]
    assert flux_divergence(flux, 0.25).sum() == 0
    np.testing.assert_array_equal(periodic, [4, 3, -1, 2, 4, 3])


def test_wall_ghosts_reverse_momentum_only():
    from cfd_python.advanced.fv import ghost_cells

    q = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    wall = ghost_cells(q, "wall", odd_component=1)
    np.testing.assert_array_equal(wall[:, 0], [1, -4, 7])
    np.testing.assert_array_equal(wall[:, -1], [3, -6, 9])
    np.testing.assert_array_equal(wall[:, 1:-1], q)
    np.testing.assert_array_equal(ghost_cells(q, "outflow")[:, 0], q[:, 0])


def test_hll_reduces_to_the_upstream_flux_in_supersonic_regions():
    from cfd_python.advanced.fv import hll_flux

    left = np.array([3.0, 4.0, 5.0])
    right = np.array([2.0, 1.0, 0.0])
    result = hll_flux(left, right, 2 * left, 2 * right, [1, -3, 0], [3, -1, 0])
    np.testing.assert_array_equal(result, [6, 2, 0])


def test_step_cell_averages_conserve_the_integral_through_a_cut_cell():
    from cfd_python.advanced.grid import step_averages

    grid = LineGrid(21, -1, 1)
    averages = step_averages(grid, 0, [2, 1], [4, -1])
    np.testing.assert_allclose(averages[:, 10], [3, 0], atol=1e-14)
    np.testing.assert_allclose(grid.dx * averages.sum(axis=1), [6, 0], atol=1e-14)


def test_hll_flux_keeps_fractional_values_for_integer_input_arrays():
    from cfd_python.advanced.fv import hll_flux

    flux = hll_flux(np.array([1]), np.array([4]), np.array([0]), np.array([2]), -1, 1)
    np.testing.assert_array_equal(flux, [-0.5])
