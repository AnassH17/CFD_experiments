import json

import numpy as np
import pytest

from cfd_python.__main__ import main
from cfd_python.examples import LESSONS


@pytest.mark.parametrize("name", LESSONS)
def test_lesson_returns_consistent_finite_data(name):
    _, solve = LESSONS[name]
    example = solve(8)
    shape = (example.x.size,) if example.y is None else (example.y.size, example.x.size)
    for values in example.fields.values():
        assert values.shape == shape
        assert np.isfinite(values).all()
    assert all(np.isfinite(value) for value in example.metrics.values())


def test_cli_lists_all_twelve_lessons(capsys):
    main(["list"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 12
    assert lines[0].startswith("01-advection-1d")
    assert lines[-1].startswith("12-channel")


def test_cli_exports_metrics_and_field_arrays(tmp_path):
    main(["run", "10-poisson", "--resolution", "16", "--out", str(tmp_path)])
    folder = tmp_path / "10-poisson"
    report = json.loads((folder / "metrics.json").read_text())
    assert report["resolution"] == 16
    with np.load(folder / "fields.npz") as data:
        assert data["numerical"].shape == (17, 17)
        error = np.max(np.abs(data["exact"] - data["numerical"]))
    assert report["metrics"]["linf_error"] == pytest.approx(error)


def test_cli_rejects_resolution_below_eight(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "10-poisson", "--resolution", "7"])
    assert exc_info.value.code == 2
    assert "at least eight" in capsys.readouterr().err
