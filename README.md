# Code for “A Measure-Theoretic Formulation of Behavioral Systems”

This repository contains code to reproduce the numerical studies in the paper
“A Measure-Theoretic Formulation of Behavioral Systems” by Victor M. Preciado.

## Repository Contents

- `scripts/`
  - `run_all.py`: runs every numerical study and regenerates all tracked outputs.
  - `scalar_polynomial_sos.py`: reproduces the scalar polynomial moment-SOS study.
  - `nonlinear_control_sos.py`: reproduces the nonlinear-control numerical summary.
  - `lti_hankel_validation.py`: reproduces the data-driven LTI validation study.
- `src/behavioral_measures/`
  - reusable utilities for moment relaxations, nonlinear dynamics, Hankel matrices,
    LTI validation, and plotting.
- `figures/`
  - generated PDF/PNG figures for the scalar SOS and LTI validation studies.
- `results/`
  - CSV summaries and a consolidated `summary.txt` file with the key values used in
    the manuscript.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The scripts use CVXPY with the SCS solver for the moment-SOS relaxations and
OSQP for the linearized MPC baseline.

## Reproduction

From the repository root, run:

```bash
python scripts/run_all.py
```

This command regenerates:

- `figures/fig_scalar_sos.pdf`
- `figures/fig_scalar_sos.png`
- `figures/fig_lti_validation.pdf`
- `figures/fig_lti_validation.png`
- `results/scalar_sos_results.csv`
- `results/nonlinear_control_results.csv`
- `results/lti_validation_results.csv`
- `results/summary.txt`

## Numerical Studies

The repository reproduces the three studies discussed in the paper:

1. Scalar polynomial feasible-set / moment-SOS study:
   nested projected feasible sets for relaxation orders `r = 1, 2, 3`.
2. Nonlinear control via moment-SOS relaxation:
   the deterministic moment-SOS cost, the linearized-MPC baseline, and a
   fixed-seed Monte Carlo estimate for the distributional-initial-condition
   variant reported in the manuscript.
3. Data-driven LTI validation:
   Hankel rank, trajectory residuals, degree-one residual, and covariance
   identity residual for the measure-level Fundamental Lemma.

## Expected Outputs

The regenerated results should be close to the manuscript values:

- scalar projected areas near `3.3303`, `3.0841`, and `2.7152`,
- nonlinear costs near `J_SOS = 3.8570`, `J_lin = 4.2320`,
  `J_dist = 4.0913`, and Jensen gap `0.2343`,
- LTI validation with Hankel rank `8`, degree-one residual around
  `2.09e-16`, and covariance residual around `7.7e-16`.

Small numerical differences are possible across platforms, solver versions, and
BLAS/LAPACK backends.

## License

This repository is released under the MIT License. See [LICENSE](LICENSE).
