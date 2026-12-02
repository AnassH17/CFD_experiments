"""Grid refinement studies against analytical solutions."""

from math import log

from .examples import LESSONS


STUDY_LESSONS = (
    "01-advection-1d",
    "03-diffusion-1d",
    "05-advection-2d",
    "07-diffusion-2d",
    "10-poisson",
)


def convergence_study(lesson, resolutions):
    """Measure the maximum solution error and observed order on each grid."""
    if lesson not in STUDY_LESSONS:
        raise ValueError(f"{lesson} has no refinement study")
    if len(resolutions) < 2 or any(count < 8 for count in resolutions):
        raise ValueError("use at least two resolutions of eight or more")
    if any(left >= right for left, right in zip(resolutions, resolutions[1:])):
        raise ValueError("resolutions must be strictly increasing")

    _, solve = LESSONS[lesson]
    rows = []
    for resolution in resolutions:
        error = solve(resolution).metrics["linf_error"]
        order = None
        if rows and rows[-1]["linf_error"] > 0 and error > 0:
            previous = rows[-1]
            order = log(previous["linf_error"] / error) / log(resolution / previous["resolution"])
        rows.append({"resolution": resolution, "linf_error": error, "observed_order": order})
    return rows
