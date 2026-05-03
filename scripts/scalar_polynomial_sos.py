from __future__ import annotations

import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from behavioral_measures.plotting import plot_scalar_sos, save_pdf_and_png
from behavioral_measures.sos_utils import run_scalar_polynomial_study


def main() -> None:
    figures_dir = ROOT / "figures"
    results_dir = ROOT / "results"
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    study = run_scalar_polynomial_study()
    figure = plot_scalar_sos(study)
    save_pdf_and_png(figure, figures_dir / "fig_scalar_sos")

    csv_path = results_dir / "scalar_sos_results.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "order",
                "projected_area",
                "num_moments",
                "moment_matrix_size",
                "localizing_size",
            ],
        )
        writer.writeheader()
        for order in [1, 2, 3]:
            dimensions = study["dimensions"][order]
            writer.writerow(
                {
                    "order": order,
                    "projected_area": f"{study['areas'][order]:.4f}",
                    "num_moments": dimensions["num_moments"],
                    "moment_matrix_size": dimensions["moment_matrix_size"],
                    "localizing_size": dimensions["localizing_size"],
                }
            )

    print("Scalar polynomial SOS study")
    for order in [1, 2, 3]:
        print(
            f"  r={order}: area={study['areas'][order]:.4f}, "
            f"moments={study['dimensions'][order]['num_moments']}"
        )
    print(f"  Figure: {figures_dir / 'fig_scalar_sos.pdf'}")
    print(f"  Results: {csv_path}")


if __name__ == "__main__":
    main()
