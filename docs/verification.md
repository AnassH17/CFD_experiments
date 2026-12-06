# Reference verification

The installed command completed all twelve lessons at resolution 32, writing
a PNG, a NumPy archive, and a JSON report for each. The pytest suite passed
73 tests under Python 3.13 with NumPy 2.3.1, SciPy 1.16.0, and Matplotlib 3.10.8.

## Convergence against exact solutions

These orders use the error ratio between resolutions 32 and 64. Each study
also measures the error at resolution 16.

| Lesson | Maximum error at 32 | Maximum error at 64 | Observed order |
| --- | ---: | ---: | ---: |
| 1D advection | 1.209e-2 | 6.121e-3 | 0.981 |
| 1D diffusion | 3.661e-4 | 9.152e-5 | 2.000 |
| 2D advection | 7.560e-2 | 3.809e-2 | 0.989 |
| 2D diffusion | 1.571e-3 | 3.932e-4 | 1.999 |
| Poisson | 8.036e-4 | 2.008e-4 | 2.001 |

Reproduce a row with `cfd-python study 10-poisson --resolutions 16 32 64`.
Select the corresponding lesson ID for the other rows. A small Poisson
residual measures how accurately the discrete equations were solved. The
table measures error against the continuous solution.

## Incompressible flow

At time 2, the cavity's maximum absolute discrete divergence was
$6.59\times10^{-15}$. At time 12, the maximum difference between the
channel velocity and the steady Poiseuille profile was $2.44\times10^{-4}$
on the 32-cell wall-normal grid. The solver produces the cavity pressure
and velocity at the requested time. These checks cover discrete mass
balance and the channel's analytical profile.

```bash
cfd-python run all --out results/default
python -m pytest -q
```
