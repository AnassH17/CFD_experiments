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
