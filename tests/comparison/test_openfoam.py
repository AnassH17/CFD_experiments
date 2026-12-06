import json
import os
from pathlib import Path
import sys
import textwrap

import numpy as np
import pytest

from cfd_python.__main__ import main
from cfd_python.comparison import openfoam
from cfd_python.comparison.cases import openfoam_cavity
from cfd_python.comparison.cli import CASES


def test_read_native_vector_formats(tmp_path):
    field = tmp_path / "U"
    field.write_text(
        "// internalField uniform (4 5 6);\n"
        "internalField nonuniform List<vector>\n2\n(\n(1 0 -2e-2)\n(0 3 0.5)\n);\n"
        "boundaryField { lid { value uniform (3 4 5); } }\n"
    )
    np.testing.assert_array_equal(openfoam.read_vector_field(field, 2), [[1, 0, -0.02], [0, 3, 0.5]])
    with pytest.raises(RuntimeError, match="Expected 3"):
        openfoam.read_vector_field(field, 3)

    field.write_text("internalField uniform (0.25 -1 0);")
    np.testing.assert_array_equal(openfoam.read_vector_field(field, 2), [[0.25, -1, 0]] * 2)


def test_reject_duplicate_cell_centers():
    centers = np.full((16, 3), 0.125)
    with pytest.raises(RuntimeError, match="cell centers"):
        openfoam.structured_velocity(centers, np.zeros_like(centers), 4)


@pytest.fixture
def foam_executables(tmp_path, monkeypatch):
    commands = tmp_path / "bin"
    commands.mkdir()
    harness = textwrap.dedent(r"""
        from pathlib import Path
        import re
        import sys

        command = Path(sys.argv[0]).name
        case = Path(sys.argv[sys.argv.index("-case") + 1])
        assert Path.cwd() == case and " " not in str(case)
        block = (case / "system/blockMeshDict").read_text()
        n = int(re.search(r"\((\d+) \d+ 1\) simpleGrading", block)[1])
        axis = [(i + 0.5) / n for i in range(n)]
        xy = [(x, y) for y in reversed(axis) for x in reversed(axis)]

        def write_field(name, rows):
            output = case / "2" / name
            output.parent.mkdir(exist_ok=True)
            data = "\n".join(f"({a} {b} {c})" for a, b, c in rows)
            output.write_text(f"internalField nonuniform List<vector>\n{n*n}\n(\n{data}\n);\n")

        if command == "icoFoam":
            print("| Version: fixture |")
            write_field("U", [(x + 2*y, y - x, 0) for x, y in xy])
        elif command == "postProcess":
            assert sys.argv[3:] == ["-func", "writeCellCentres", "-latestTime"]
            write_field("C", [(x, y, 0.05) for x, y in xy])
        else:
            assert command == "blockMesh"
            print("Synthetic mesh fixture")
    """)
    for name in openfoam.COMMANDS:
        executable = commands / name
        executable.write_text(f"#!{Path(sys.executable).resolve()}\n" + harness)
        executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(commands) + os.pathsep + os.environ.get("PATH", ""))


def test_pipeline_exports_centerlines_and_keeps_case_files(tmp_path, foam_executables):
    out = tmp_path / "results with spaces"
    main(["compare", "run", "openfoam-cavity", "--resolution", "8", "9", "--out", str(out)])
    for resolution in (8, 9):
        run, = (out / "openfoam-cavity" / f"resolution-{resolution}").glob("run-*")
        report = json.loads((run / "metrics.json").read_text())
        assert report["backend_version"] == "fixture"
        assert report["metrics"]["time"] == 2
        assert report["metrics"]["reynolds_number"] == 50
        for command in openfoam.COMMANDS:
            assert (run / "case" / f"{command}.log").exists()
        assert "@" not in (run / "case/system/controlDict").read_text()
        assert (run / "solution.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        with np.load(run / "fields.npz") as arrays:
            x, y = arrays["x"], arrays["y"]
            np.testing.assert_allclose(arrays["openfoam_u"], x[None, :] + 2 * y[:, None])
            np.testing.assert_allclose(arrays["OpenFOAM u"], 0.5 + 2 * y)
            np.testing.assert_allclose(arrays["OpenFOAM v"], 0.5 - x)


def test_all_continues_when_one_backend_is_missing(tmp_path, foam_executables, monkeypatch, capsys):
    title, _, solve = CASES["fipy-boundary-layer"]

    def unavailable():
        raise RuntimeError("FiPy fixture unavailable")

    monkeypatch.setitem(CASES, "fipy-boundary-layer", (title, unavailable, solve))
    args = ["compare", "run", "all", "--resolution", "8", "--no-plots", "--out", str(tmp_path)]
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 1
    assert "FiPy fixture unavailable" in capsys.readouterr().err
    assert len(list(tmp_path.glob("openfoam-cavity/resolution-8/run-*/metrics.json"))) == 1


def test_native_openfoam_matches_educational_cavity(tmp_path):
    try:
        commands = openfoam.required_commands()
    except RuntimeError as error:
        pytest.skip(str(error))
    result = openfoam_cavity(16, tmp_path, commands)
    metrics = result.plot.metrics
    assert metrics["velocity_rms_difference"] < 0.08
    assert np.max(result.fields["openfoam_u"]) > 0.5
