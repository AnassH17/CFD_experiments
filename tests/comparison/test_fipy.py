import json
from types import SimpleNamespace
import sys
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from cfd_python.__main__ import main
from cfd_python.comparison.cases import fipy_boundary_layer, load_fipy


def test_compare_list_can_run_without_external_solvers(capsys):
    main(["compare", "list"])
    lines = capsys.readouterr().out
    assert "fipy-boundary-layer" in lines and "openfoam-cavity" in lines


@pytest.mark.parametrize("resolution", [32, 64])
def test_native_fipy_matches_analytical_boundary_layer(resolution, tmp_path):
    fipy = pytest.importorskip("fipy")
    result = fipy_boundary_layer(resolution, tmp_path, fipy)
    assert result.backend == "FiPy"
    assert result.plot.metrics["fipy_linf_error"] < 0.03
    assert np.argmax(result.plot.fields["FiPy"]) == resolution - 1
    assert result.plot.metrics["python_linf_error"] < 1e-12


def test_missing_fipy_has_an_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "fipy", None)
    with pytest.raises(RuntimeError, match=r"\.\[comparison\]"):
        load_fipy()


def test_fipy_recipe_and_cli_export_with_test_double(tmp_path, monkeypatch):
    mesh = SimpleNamespace(facesLeft=object(), facesRight=object())
    variable = SimpleNamespace(value=np.linspace(0, 0.8, 8), constrain=Mock())
    diffusion = MagicMock()
    backend = SimpleNamespace(
        Grid1D=Mock(return_value=mesh), CellVariable=Mock(return_value=variable),
        DiffusionTerm=Mock(return_value=diffusion), ExponentialConvectionTerm=Mock(),
        __version__="fixture",
    )
    monkeypatch.setitem(sys.modules, "fipy", backend)
    main(["compare", "run", "fipy-boundary-layer", "--resolution", "8", "--no-plots", "--out", str(tmp_path)])
    backend.Grid1D.assert_called_once_with(nx=8, dx=0.125)
    backend.ExponentialConvectionTerm.assert_called_once_with(coeff=(-1.0,))
    diffusion.__add__.return_value.solve.assert_called_once_with(var=variable)
    assert variable.constrain.call_args_list[0].args == (0.0, mesh.facesLeft)
    assert variable.constrain.call_args_list[1].args == (1.0, mesh.facesRight)
    run, = (tmp_path / "fipy-boundary-layer" / "resolution-8").glob("run-*")
    report = json.loads((run / "metrics.json").read_text())
    assert report["backend_version"] == "fixture"
    with np.load(run / "fields.npz") as data:
        error = np.max(np.abs(data["FiPy"] - data["exact"]))
    assert report["metrics"]["fipy_linf_error"] == pytest.approx(error)
    assert not (run / "solution.png").exists()
