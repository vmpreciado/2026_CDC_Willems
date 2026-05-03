from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_single_row_csv(path: Path) -> dict[str, str]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return next(reader)


def read_scalar_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    scripts = [
        ROOT / "scripts" / "scalar_polynomial_sos.py",
        ROOT / "scripts" / "nonlinear_control_sos.py",
        ROOT / "scripts" / "lti_hankel_validation.py",
    ]

    for script in scripts:
        subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)

    scalar = read_scalar_rows(ROOT / "results" / "scalar_sos_results.csv")
    nonlinear = read_single_row_csv(ROOT / "results" / "nonlinear_control_results.csv")
    lti = read_single_row_csv(ROOT / "results" / "lti_validation_results.csv")

    summary_lines = [
        "Code for “A Measure-Theoretic Formulation of Behavioral Systems”",
        "",
        "Scalar polynomial SOS study",
    ]
    for row in scalar:
        summary_lines.append(
            f"  r={row['order']}: area={row['projected_area']}, "
            f"moments={row['num_moments']}, "
            f"moment_matrix={row['moment_matrix_size']}"
        )

    summary_lines.extend(
        [
            "",
            "Nonlinear control study",
            f"  J_SOS  = {nonlinear['J_SOS']}",
            f"  J_nl   = {nonlinear['J_nonlinear']}",
            f"  J_lin  = {nonlinear['J_linearized']}",
            f"  J_dist = {nonlinear['J_distributional_mc']}",
            f"  Jensen gap = {nonlinear['Jensen_gap']}",
            "",
            "Data-driven LTI validation",
            f"  Hankel size = {lti['rows']} x {lti['cols']}",
            f"  Rank = {lti['rank']}",
            f"  Median residual = {lti['median_residual']}",
            f"  Degree-one residual = {lti['degree_one_residual']}",
            f"  Covariance residual = {lti['covariance_residual']}",
            "",
            "Generated outputs",
            "  figures/fig_scalar_sos.pdf",
            "  figures/fig_scalar_sos.png",
            "  figures/fig_lti_validation.pdf",
            "  figures/fig_lti_validation.png",
            "  results/scalar_sos_results.csv",
            "  results/nonlinear_control_results.csv",
            "  results/lti_validation_results.csv",
        ]
    )

    summary_path = ROOT / "results" / "summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n")
    print(f"\nWrote consolidated summary to {summary_path}")
    print(summary_path.read_text())


if __name__ == "__main__":
    main()
