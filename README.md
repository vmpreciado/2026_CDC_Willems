# A Measure-Theoretic Formulation of Behavioral Systems

Companion code by Victor M. Preciado for the three numerical studies in Section V of the original preprint. The examples cover moment relaxations, nonlinear control, and data-driven validation of the measure-level Fundamental Lemma.

[Preprint version used by this code](https://arxiv.org/abs/2605.01558v1) · [Latest preprint revision](https://arxiv.org/abs/2605.01558)

## Reproduce the studies

From a terminal, clone the repository and create a Python virtual environment.

```bash
git clone https://github.com/vmpreciado/behavioral-systems-measures.git
cd behavioral-systems-measures
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_all.py
```

The runner executes all three studies and overwrites their generated files in `figures/` and `results/`. Compare the console output with the checked-in [summary](results/summary.txt). The scripts generate their inputs locally. CVXPY uses SCS for the moment relaxations and OSQP for the linearized MPC baseline.

## Repository layout

| Directory | Contents |
| --- | --- |
| [`scripts/`](scripts/) | Reproduction entry point and one script per study |
| [`src/behavioral_measures/`](src/behavioral_measures/) | Shared numerical and plotting functions |
| [`figures/`](figures/) | Generated figures in PDF and PNG |
| [`results/`](results/) | Generated CSV files and consolidated summary |

## Find a study

Run an individual study with `python scripts/<script-name>.py`.

| Preprint section | Script | Outputs |
| --- | --- | --- |
| V-A · Scalar polynomial feasible sets | [`scalar_polynomial_sos.py`](scripts/scalar_polynomial_sos.py) | [CSV](results/scalar_sos_results.csv) · [PDF](figures/fig_scalar_sos.pdf) |
| V-B · Nonlinear control via moment-SOS | [`nonlinear_control_sos.py`](scripts/nonlinear_control_sos.py) | [CSV](results/nonlinear_control_results.csv) |
| V-C · Data-driven LTI validation | [`lti_hankel_validation.py`](scripts/lti_hankel_validation.py) | [CSV](results/lti_validation_results.csv) · [PDF](figures/fig_lti_validation.pdf) |

The checked-in results report projected areas of approximately 3.3303, 3.0841, and 2.7152, nonlinear costs of 3.8570 (moment-SOS) and 4.2320 (linearized MPC), and Hankel rank 8. The checked-in distributional Monte Carlo estimate is 4.0932 with a Jensen gap of 0.2362. Section V-B of the preprint reports 4.0913 and 0.2343, respectively. Numerical results can vary with solver and library versions.

## Citation and license

Victor M. Preciado. *A Measure-Theoretic Formulation of Behavioral Systems*. arXiv:2605.01558v1, 2026. [Preprint](https://arxiv.org/abs/2605.01558v1)

The code is available under the [MIT License](LICENSE).
