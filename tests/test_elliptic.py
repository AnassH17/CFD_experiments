import numpy as np
import pytest

from cfd_python import elliptic


def test_laplace_recovers_bilinear_harmonic_solution_on_rectangular_grid():
    x = np.linspace(0, 2, 25)[None, :]
    y = np.linspace(0, 1, 16)[:, None]
    exact = 1 + x - 2 * y + x * y
    boundary = exact.copy()
    boundary[1:-1, 1:-1] = -999
    result = elliptic.solve_laplace(boundary, 2 / 24, 1 / 15)
    np.testing.assert_allclose(result, exact, atol=1e-13)
    np.testing.assert_allclose(elliptic.laplacian(result, 2 / 24, 1 / 15), 0, atol=2e-12)


def test_poisson_preserves_boundaries_and_checks_source_sign():
    x, y = np.meshgrid(np.linspace(0, 1, 21), np.linspace(0, 2, 31))
    exact = x**2 + y**2
    source = np.full(exact.shape, 4.0)
    result = elliptic.solve_poisson(source, 1 / 20, 2 / 30, boundary=exact)
    np.testing.assert_allclose(result, exact, atol=1e-13)


def test_poisson_converges_at_second_order_for_manufactured_solution():
    def error(n):
        axis = np.linspace(0, 1, n + 1)
        mode = np.sin(np.pi * axis)
        exact = np.outer(mode, mode)
        source = -2 * np.pi**2 * exact
        result = elliptic.solve_poisson(source, 1 / n, 1 / n)
        residual = elliptic.laplacian(result, 1 / n, 1 / n) - source[1:-1, 1:-1]
        assert np.max(np.abs(residual)) < 1e-11
        return np.max(np.abs(result - exact))

    assert 3.9 < error(16) / error(32) < 4.1


@pytest.mark.parametrize(
    ("source", "dx", "boundary", "message"),
    [
        (np.ones((2, 2)), 1.0, None, "grid"),
        (np.ones((3, 3)), np.inf, None, "dx"),
        (np.ones((3, 3)), 1.0, np.zeros((4, 4)), "boundary"),
    ],
)
def test_poisson_rejects_bad_grid(source, dx, boundary, message):
    with pytest.raises(ValueError, match=message):
        elliptic.solve_poisson(source, dx, 1, boundary=boundary)
