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
