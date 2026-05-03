from __future__ import annotations

import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from behavioral_measures.sos_utils import run_nonlinear_control_study


def main() -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    study = run_nonlinear_control_study()
    csv_path = results_dir / "nonlinear_control_results.csv"
    deterministic = study["deterministic"]
    baseline = study["baseline"]
    relaxation = study["relaxation"]
    distributional = study["distributional"]

    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "J_SOS",
                "J_nonlinear",
                "J_linearized",
                "J_distributional_mc",
                "Jensen_gap",
                "u0_star",
                "u1_star",
                "u0_linearized",
                "u1_linearized",
                "distributional_samples",
                "distributional_seed",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "J_SOS": f"{relaxation['lower_bound']:.4f}",
                "J_nonlinear": f"{deterministic['cost']:.4f}",
                "J_linearized": f"{baseline['cost']:.4f}",
                "J_distributional_mc": f"{distributional['estimated_cost']:.4f}",
                "Jensen_gap": f"{study['jensen_gap']:.4f}",
                "u0_star": f"{deterministic['u_star'][0]:.4f}",
                "u1_star": f"{deterministic['u_star'][1]:.4f}",
                "u0_linearized": f"{baseline['u_lin'][0]:.4f}",
                "u1_linearized": f"{baseline['u_lin'][1]:.4f}",
                "distributional_samples": distributional["sample_count"],
                "distributional_seed": distributional["seed"],
            }
        )

    print("Nonlinear control study")
    print(f"  J_SOS  = {relaxation['lower_bound']:.4f}")
    print(f"  J_nl   = {deterministic['cost']:.4f}")
    print(f"  J_lin  = {baseline['cost']:.4f}")
    print(f"  J_dist = {distributional['estimated_cost']:.4f}")
    print(f"  Jensen gap = {study['jensen_gap']:.4f}")
    print(f"  Results: {csv_path}")


if __name__ == "__main__":
    main()
