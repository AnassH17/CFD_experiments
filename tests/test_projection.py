import numpy as np
import pytest

from cfd_python.projection import MACGrid, PressureProjector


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


@pytest.mark.parametrize("periodic_x", [False, True])
def test_projection_removes_divergence_and_preserves_no_penetration(periodic_x):
    grid = MACGrid(11, 6, lx=2, ly=0.7, periodic_x=periodic_x)
    rng = np.random.default_rng(51)
    u, v = [rng.normal(size=shape) for shape in grid.velocity_shapes]
    v[[0, -1]] = 0
    if not periodic_x:
        u[:, [0, -1]] = 0

    projector = PressureProjector(grid)
    result_u, result_v, pressure = projector.project(u, v, dt=0.05)
    assert np.max(np.abs(grid.divergence(result_u, result_v))) < 1e-11
    np.testing.assert_array_equal(result_v[[0, -1]], 0)
    if not periodic_x:
        np.testing.assert_array_equal(result_u[:, [0, -1]], 0)
    assert pressure.mean() == pytest.approx(0, abs=1e-14)
    assert np.sum(result_u**2) + np.sum(result_v**2) <= np.sum(u**2) + np.sum(v**2)
    again_u, again_v, _ = projector.project(result_u, result_v)
    np.testing.assert_allclose(again_u, result_u, atol=1e-12)
    np.testing.assert_allclose(again_v, result_v, atol=1e-12)


def test_projection_removes_a_known_gradient_and_recovers_its_pressure():
    grid = MACGrid(7, 5, periodic_x=True)
    pressure = np.random.default_rng(5).normal(size=(grid.ny, grid.nx))
    gx, gy = grid.gradient(pressure)
    u, v, recovered = PressureProjector(grid).project(0.25 * gx, 0.25 * gy, dt=0.25)
    np.testing.assert_allclose(u, 0, atol=1e-12)
    np.testing.assert_allclose(v, 0, atol=1e-12)
    np.testing.assert_allclose(recovered, pressure - pressure.mean(), atol=1e-12)


def test_projection_requires_impermeable_wall_normal_velocities():
    grid = MACGrid(4, 4)
    u, v = [np.zeros(shape) for shape in grid.velocity_shapes]
    v[0, 1] = 1
    with pytest.raises(ValueError, match="wall-normal"):
        PressureProjector(grid).project(u, v)
