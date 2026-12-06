import numpy as np
import pytest

from cfd_python.advanced.grid import LineGrid
from cfd_python.advanced import steady


def test_exact_profile_recovers_pure_diffusion_and_large_peclet_limits():
    grid = LineGrid(10, -2, 0)
    x = np.array([-2, -1, 0])
    np.testing.assert_array_equal(steady.exact_profile(grid, x, speed=0, diffusivity=0.1), [0, 0.5, 1])
    np.testing.assert_allclose(steady.exact_profile(grid, x, speed=100, diffusivity=0.1), [0, 0, 1])
    np.testing.assert_allclose(steady.exact_profile(grid, x, speed=-100, diffusivity=0.1), [0, 1, 1])


@pytest.mark.parametrize("scheme", ["centered", "upwind"])
def test_steady_finite_volume_preserves_face_flux_and_linear_diffusion(scheme):
    grid = LineGrid(15, -1, 2)
    result = steady.solve(grid, speed=0, diffusivity=0.2, left_value=2, right_value=5, scheme=scheme)
    np.testing.assert_allclose(result.values, 3 + grid.centers)
    np.testing.assert_allclose(result.flux, -0.2, atol=1e-14)


@pytest.mark.parametrize("speed", [1, -1])
def test_upwind_suppresses_high_peclet_centered_oscillations(speed):
    grid = LineGrid(12)
    kwargs = {"speed": speed, "diffusivity": 0.01}
    centered = steady.solve(grid, **kwargs, scheme="centered")
    upwind = steady.solve(grid, **kwargs, scheme="upwind")
    assert abs(centered.cell_peclet) > 2
    assert (centered.values < 0).any() or (centered.values > 1).any()
    assert np.all((upwind.values >= 0) & (upwind.values <= 1))
    np.testing.assert_allclose(np.diff(upwind.flux), 0, atol=1e-13)


@pytest.mark.parametrize("speed", [0.0, 0.4, -0.4, 25.0, -25.0])
def test_exponential_fitting_recovers_exact_values_and_constant_flux(speed):
    grid = LineGrid(25, 2, 3)
    kwargs = {"speed": speed, "diffusivity": 0.05, "left_value": 1.1, "right_value": 2.3}
    result = steady.solve(grid, **kwargs, scheme="fitted")
    exact = steady.exact_profile(grid, grid.centers, **kwargs)
    np.testing.assert_allclose(result.values, exact, atol=1e-13)
    np.testing.assert_allclose(np.diff(result.flux), 0, atol=1e-12)


def test_centered_scheme_converges_quadratically_at_resolved_peclet_number():
    def error(n):
        grid = LineGrid(n)
        kwargs = {"speed": 0.6, "diffusivity": 0.2}
        result = steady.solve(grid, **kwargs, scheme="centered")
        return np.max(np.abs(result.values - steady.exact_profile(grid, grid.centers, **kwargs)))

    assert error(20) / error(40) == pytest.approx(4, abs=0.3)
