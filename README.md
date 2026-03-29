# Behavioral Systems via Occupation Measures

**Author:** Victor M. Preciado
**Affiliation:** Department of Electrical and Systems Engineering, University of Pennsylvania
**Contact:** preciado@seas.upenn.edu
**Venue:** IEEE Conference on Decision and Control (CDC) 2026

---

## Overview

This paper introduces a measure-theoretic generalization of Willems' behavioral systems theory in which the behavior of a dynamical system is represented as a convex set of probability measures on trajectory space satisfying linear dynamics-consistency constraints. The framework preserves the coordinate-free spirit of the behavioral approach while accommodating nonlinear, stochastic, and data-driven models within a unified convex structure. Strong duality between the associated measure linear program and Bellman's dynamic programming principle is established, showing that the dual variables are precisely the value functions satisfying the Bellman recursion. For polynomial dynamics, the Lasserre hierarchy of semidefinite relaxations provides nested outer approximations of the behavioral-measure set, and the degree-one moment constraints recover the linear structure underlying Willems' Fundamental Lemma.

---

## Repository Structure

```
GitHubMaterials/
├── README.md                    # This file
├── LICENSE                      # MIT License
├── requirements.txt             # Python dependencies
├── code/
│   ├── README.md                # Code documentation
│   └── fig_sos.py               # Figure 1 generation script
├── paper/
│   ├── README.md                # Paper metadata
│   └── cdc_willems_v11.pdf      # Final submitted PDF
└── docs/
    ├── README.md                # Documentation index
    └── supplementary_notes.md  # Extended derivations and implementation notes
```

- **`code/`** — Python script that reproduces Figure 1 of the paper via SOS/SDP relaxations using CVXPY.
- **`paper/`** — Final submitted version of the conference paper in PDF format.
- **`docs/`** — Supplementary technical notes with extended proofs, derivations, and computational details not included in the 6-page conference version.

---

## Paper

[PDF](paper/cdc_willems_v11.pdf)

---

## Code

### Requirements

See [requirements.txt](requirements.txt). Install with:

```bash
pip install -r requirements.txt
```

Key dependencies: `numpy`, `matplotlib`, `cvxpy` (with SCS solver).
A working LaTeX installation is required for Type 1 font rendering (`text.usetex=True`).

### Running the Figure Generation Script

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the script:
   ```bash
   python code/fig_sos.py
   ```
3. Output: `fig_sos_convergence.pdf` is written to the working directory.

### What the Script Does

The script `fig_sos.py` computes nested outer approximations of the behavioral-measure set `M_B` for the scalar polynomial system `x_{t+1} = x_t^2 + u_t` with `x_t, u_t in [-1, 1]`. For each relaxation order `r = 1, 2, 3`, it constructs the truncated Lasserre SDP relaxation `M_B^(r)` by enforcing moment matrix positivity (`M_r(m) >= 0`), localizing matrix constraints for the box constraints on `x_t`, `u_t`, `x_{t+1}`, and linear dynamics-consistency constraints derived from the polynomial dynamics. The boundary of each `M_B^(r)` in the `(E[x_t * u_t], E[x_{t+1}])` cross-moment plane is traced via a parametric support-function optimization: for each of 72 equally-spaced angles `theta`, the script solves a separate SDP maximizing `cos(theta) * E[x_t u_t] + sin(theta) * E[x_{t+1}]`. The resulting figure overlays the three nested boundary curves with 500 sampled true trajectory points (gray) and the exact feasible boundary (black), illustrating progressive tightening of the hierarchy. The projected feasible area decreases monotonically from 3.330 to 3.084 to 2.715 for `r = 1, 2, 3`, a cumulative reduction of 18%.

---

## Key Results

- **Behavioral-measure framework:** The set `M_B` of all probability measures on trajectory space satisfying dynamics-consistency constraints is convex and weakly closed, with extreme points precisely the Dirac masses supported on deterministic admissible trajectories (Theorems 1–2).
- **Strong duality and Bellman equivalence:** The dual of the measure-valued optimal control LP recovers Bellman's dynamic programming recursion exactly, with the dual variables playing the role of value functions; strong duality holds under a Slater condition (Theorem 3).
- **Polynomial moment hierarchy and Fundamental Lemma:** For polynomial dynamics, successive SDP relaxations yield nested outer approximations of `M_B` converging to the true moment cone; for LTI dynamics, the degree-one moment constraints recover the column-space structure of the Hankel matrices in Willems' Fundamental Lemma (Theorem 4, Corollary 1).

---

## Citation

```bibtex
@inproceedings{Preciado2026behavioral,
  author    = {Victor M. Preciado},
  title     = {Behavioral Systems via Occupation Measures},
  booktitle = {Proceedings of the IEEE Conference on
               Decision and Control (CDC)},
  year      = {2026},
  note      = {To appear}
}
```

---

## License

This repository is released under the MIT License. See [LICENSE](LICENSE) for details.
