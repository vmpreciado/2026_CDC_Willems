# Code

## fig_sos.py

- **Purpose:** Generates Figure 1 of the paper "Behavioral Systems via Occupation Measures" (CDC 2026).
- **System:** Scalar polynomial system `x_{t+1} = x_t^2 + u_t`, with `x_t, u_t in [-1, 1]`.
- **Method:** SOS relaxations of the behavioral-measure set via the Lasserre moment hierarchy.
- **Relaxation orders:** `r = 1, 2, 3`, yielding nested outer approximations `M_B^(1) ⊇ M_B^(2) ⊇ M_B^(3)`.
- **SDP solver:** CVXPY with the SCS conic solver backend.
- **Output:** `fig_sos_convergence.pdf` — single-panel figure in the `(E[x_t u_t], E[x_{t+1}])` cross-moment plane.

---

## Reproducing Figure 1

Follow these steps to reproduce Figure 1 from the paper:

1. **Install dependencies** (from the repository root):
   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure LaTeX is installed** (required for Type 1 fonts — see Font Requirements below).

3. **Run the script** from the repository root:
   ```bash
   python code/fig_sos.py
   ```

4. **Expected output:** The script prints progress messages for each relaxation order and saves `fig_sos_convergence.pdf` to the working directory. Expected console output:
   ```
   Sampling true trajectories...
   Computing true feasible boundary in cross-moment space...
   Tracing cross-moment boundary for r=1...
     r=1: cross_bnd=72 pts, cross_area=3.3303
   Tracing cross-moment boundary for r=2...
     r=2: cross_bnd=72 pts, cross_area=3.0841
   Tracing cross-moment boundary for r=3...
     r=3: cross_bnd=72 pts, cross_area=2.7152
   Areas: r=1: 3.330, r=2: 3.084, r=3: 2.715
   ```

5. **Expected figure:** Three nested boundary curves in the `(E[x_t u_t], E[x_{t+1}])` plane:
   - `r=1`: dotted blue (outermost)
   - `r=2`: dashed blue
   - `r=3`: solid blue (innermost, nearly matching the true boundary)
   - True trajectories: gray scatter points
   - True boundary: solid black curve

**Note:** The script solves 3 × 72 = 216 separate SDPs. Total runtime is approximately 2–5 minutes on a modern laptop, depending on the machine and solver version.

---

## Font Requirements for IEEE Submission

The script sets `text.usetex=True` in matplotlib, which routes all text rendering through the local LaTeX installation. This produces **Type 1 fonts**, which are required for IEEE PDF eXpress compliance. Type 3 fonts are rejected by the IEEE submission system.

**Requirements:**
- A working LaTeX installation (`pdflatex`, `dvipng`, and `ghostscript` must be on the system PATH).
- On macOS: install via [MacTeX](https://www.tug.org/mactex/).
- On Linux: `sudo apt install texlive-full`.
- On Windows: install [MiKTeX](https://miktex.org/) or [TeX Live](https://www.tug.org/texlive/).

If LaTeX is unavailable, set `text.usetex=False` in the `plt.rcParams.update` block near the top of `fig_sos.py`. The figure will still be generated but with Type 3 (bitmap) fonts. In that case, run ghostscript post-processing to embed Type 1 fonts:

```bash
gs -dBATCH -dNOPAUSE -sDEVICE=pdfwrite -dEmbedAllFonts=true \
   -sOutputFile=fig_sos_convergence_embedded.pdf fig_sos_convergence.pdf
```

Verify compliance with:
```bash
pdffonts fig_sos_convergence.pdf
```
All entries in the `type` column should read `Type 1`.
