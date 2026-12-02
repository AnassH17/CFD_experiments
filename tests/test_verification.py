import json

import pytest

from cfd_python.__main__ import main
from cfd_python.verification import convergence_study


@pytest.mark.parametrize(
    ("lesson", "expected_order"),
    [
        ("01-advection-1d", 1.0),
        ("03-diffusion-1d", 2.0),
        ("05-advection-2d", 1.0),
        ("07-diffusion-2d", 2.0),
        ("10-poisson", 2.0),
    ],
)
def test_refinement_studies_recover_the_expected_orders(lesson, expected_order):
    rows = convergence_study(lesson, [16, 32, 64])
    assert rows[0]["observed_order"] is None
    assert rows[-1]["linf_error"] < rows[-2]["linf_error"] < rows[0]["linf_error"]
    assert rows[-1]["observed_order"] == pytest.approx(expected_order, abs=0.16)


def test_refinement_supports_uneven_grid_ratios():
    rows = convergence_study("10-poisson", [12, 30, 48])
    assert rows[-1]["observed_order"] == pytest.approx(2, abs=0.01)


@pytest.mark.parametrize("resolutions", [[16], [7, 16], [16, 16], [32, 16]])
def test_refinement_rejects_an_invalid_sequence(resolutions):
    with pytest.raises(ValueError, match="resolutions"):
        convergence_study("10-poisson", resolutions)


def test_cli_saves_the_study_table(tmp_path, capsys):
    path = tmp_path / "nested" / "poisson.json"
    main(["study", "10-poisson", "--resolutions", "12", "24", "--out", str(path)])
    report = json.loads(path.read_text())
    assert report["lesson"] == "10-poisson"
    assert [row["resolution"] for row in report["results"]] == [12, 24]
    assert "Max error" in capsys.readouterr().out
