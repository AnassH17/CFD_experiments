import numpy as np
import pytest

from cfd_python.projection import MACGrid


@pytest.mark.parametrize("periodic_x", [False, True])
def test_gradient_and_divergence_obey_discrete_integration_by_parts(periodic_x):
    grid = MACGrid(7, 5, lx=2, ly=0.8, periodic_x=periodic_x)
    rng = np.random.default_rng(42)
    pressure = rng.normal(size=(grid.ny, grid.nx))
    u, v = [rng.normal(size=shape) for shape in grid.velocity_shapes]
    v[[0, -1]] = 0
    if not periodic_x:
        u[:, [0, -1]] = 0
    gx, gy = grid.gradient(pressure)
    div = grid.divergence(u, v)
    assert np.sum(div) == pytest.approx(0, abs=1e-13)
    assert np.sum(div * pressure) == pytest.approx(-np.sum(u * gx) - np.sum(v * gy))


@pytest.mark.parametrize("periodic_x", [False, True])
def test_cell_velocity_averages_adjacent_faces_with_wraparound(periodic_x):
    grid = MACGrid(4, 3, periodic_x=periodic_x)
    u = np.broadcast_to(np.arange(grid.velocity_shapes[0][1]), grid.velocity_shapes[0])
    v = np.broadcast_to(np.arange(4)[:, None], grid.velocity_shapes[1])
    cell_u, cell_v = grid.cell_velocity(u, v)
    expected_u = [0.5, 1.5, 2.5, 1.5 if periodic_x else 3.5]
    np.testing.assert_array_equal(cell_u, np.tile(expected_u, (3, 1)))
    np.testing.assert_array_equal(cell_v, np.tile([[0.5], [1.5], [2.5]], (1, 4)))
