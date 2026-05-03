from __future__ import annotations

import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from behavioral_measures.hankel import run_lti_validation_study
from behavioral_measures.plotting import plot_lti_validation, save_pdf_and_png


def main() -> None:
    figures_dir = ROOT / "figures"
    results_dir = ROOT / "results"
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    study = run_lti_validation_study()
    figure = plot_lti_validation(study)
    save_pdf_and_png(figure, figures_dir / "fig_lti_validation")

    csv_path = results_dir / "lti_validation_results.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "rows",
                "cols",
                "rank",
                "median_residual",
                "max_residual",
                "degree_one_residual",
                "covariance_residual",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "rows": study["rows"],
                "cols": study["cols"],
                "rank": study["rank"],
                "median_residual": f"{study['median_residual']:.6e}",
                "max_residual": f"{study['max_residual']:.6e}",
                "degree_one_residual": f"{study['degree_one_residual']:.6e}",
                "covariance_residual": f"{study['covariance_residual']:.6e}",
            }
        )

    print("Data-driven LTI validation")
    print(f"  Hankel size = {study['rows']} x {study['cols']}")
    print(f"  Rank        = {study['rank']}")
    print(f"  Median residual   = {study['median_residual']:.6e}")
    print(f"  Degree-one resid. = {study['degree_one_residual']:.6e}")
    print(f"  Covariance resid. = {study['covariance_residual']:.6e}")
    print(f"  Figure: {figures_dir / 'fig_lti_validation.pdf'}")
    print(f"  Results: {csv_path}")


if __name__ == "__main__":
    main()
