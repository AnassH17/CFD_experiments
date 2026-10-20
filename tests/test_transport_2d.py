import numpy as np
import pytest

from cfd_python import transport


def test_advection_translates_on_both_axes_of_a_rectangular_grid():
    nx, ny = 96, 64
    x = np.arange(nx) / nx
    y = 2 * np.arange(ny) / ny
    dx, dy, duration = 1 / nx, 2 / ny, 0.15
    u, v = 0.6, -0.8

    def profile(x, y):
        return np.cos(2 * np.pi * x[None, :]) + np.sin(np.pi * y[:, None])

    initial = profile(x, y)
    result = transport.advection_2d(initial, dx, dy, duration, (u, v))
    exact = profile(x - duration * u, y - duration * v)
    np.testing.assert_allclose(result, exact, atol=0.033)
    assert result.mean() == pytest.approx(initial.mean(), abs=1e-14)


def test_diffusion_damps_two_dimensional_fourier_mode():
    nx, ny = 60, 42
    dx, dy = 1 / nx, 2 / ny
    x, y = dx * np.arange(nx), dy * np.arange(ny)
    initial = np.cos(2 * np.pi * x[None, :]) * np.sin(np.pi * y[:, None])
    diffusivity, duration = 0.04, 0.2
    exact = np.exp(-diffusivity * 5 * np.pi**2 * duration) * initial
    result = transport.diffusion_2d(initial, dx, dy, duration, diffusivity)
    np.testing.assert_allclose(result, exact, atol=6e-4)
    assert result.mean() == pytest.approx(0, abs=1e-15)


def test_burgers_uses_both_components_as_advecting_velocities():
    nx, ny = 20, 45
    u0 = np.full((ny, nx), -0.5)
    y = np.arange(ny) / ny
    v0 = np.broadcast_to(np.sin(2 * np.pi * y[:, None]), (ny, nx))
    u, v = transport.burgers_2d(u0, v0, 1 / nx, 1 / ny, 0.05, viscosity=0.01)
    np.testing.assert_array_equal(u, u0)
    np.testing.assert_allclose(v, np.broadcast_to(v[:, :1], v.shape))
    assert np.max(np.abs(v - v0)) > 0.1
    assert np.max(np.abs(v)) <= 1


def test_burgers_constant_crossflow_reduces_to_linear_advection():
    nx, ny = 20, 25
    profile = np.cos(2 * np.pi * np.arange(nx) / nx)
    u0 = np.full((ny, nx), -0.5)
    v0 = np.broadcast_to(profile, (ny, nx))
    duration = 0.02  # Both solvers take the same single step.
    u, v = transport.burgers_2d(u0, v0, 1 / nx, 1 / ny, duration)
    np.testing.assert_array_equal(u, u0)
    expected = transport.advection_1d(profile, 1 / nx, duration, speed=-0.5)
    np.testing.assert_allclose(v, np.broadcast_to(expected, v.shape), atol=1e-14)


def test_burgers_rejects_mismatched_component_shapes():
    with pytest.raises(ValueError, match="same grid"):
        transport.burgers_2d(np.ones((4, 5)), np.zeros((5, 4)), 1, 1, 0.1)
