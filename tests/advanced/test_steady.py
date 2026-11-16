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
