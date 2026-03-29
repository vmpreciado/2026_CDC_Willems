"""
fig_sos.py
==========
Generates Figure 1 for the paper:
  "Behavioral Systems via Occupation Measures"
  Victor M. Preciado, CDC 2026

Description
-----------
This script computes nested outer approximations of the behavioral-measure
set M_B for the scalar polynomial system x_{t+1} = x_t^2 + u_t with
x_t, u_t in [-1, 1], using the Lasserre SOS/moment hierarchy. For each
relaxation order r = 1, 2, 3, an SDP relaxation M_B^(r) is constructed
by enforcing moment matrix positivity, localizing matrix constraints for
the box support, and linear dynamics-consistency constraints derived from
the polynomial dynamics via the binomial expansion of (x_t^2 + u_t)^k.
The boundary of each M_B^(r) in the (E[x_t*u_t], E[x_{t+1}]) cross-moment
plane is traced by solving 72 parametric support-function SDPs; the
resulting nested curves illustrate progressive tightening of the hierarchy.

System
------
  x_{t+1} = x_t^2 + u_t,  x_t, u_t in [-1, 1]

SOS Relaxation
--------------
For relaxation orders r = 1, 2, 3, the script constructs the truncated
behavioral-measure relaxation M_B^(r) via semidefinite programming (SDP)
using CVXPY. The moment matrix M_r(m) and localizing matrices enforce
positivity and support constraints. Dynamics consistency is encoded as
linear equalities among the moment variables using the identity:
  E[x_{t+1}^k] = E[(x_t^2 + u_t)^k] = sum_{j=0}^k C(k,j) E[x_t^{2(k-j)} u_t^j]
for k = 1, ..., r.

Output
------
  fig_sos_convergence.pdf -- single-panel figure showing nested boundary
  curves of M_B^(r) for r=1 (dotted), r=2 (dashed), r=3 (solid) in the
  (E[x_t*u_t], E[x_{t+1}]) cross-moment plane, overlaid with 500 sampled
  true trajectory points (gray) and the true feasible boundary (black).
  The projected feasible area decreases from 3.330 to 3.084 to 2.715 for
  r=1,2,3, a cumulative reduction of 18%.

Dependencies
------------
  See requirements.txt:
    numpy>=1.24.0
    matplotlib>=3.7.0
    cvxpy>=1.3.0
    scs>=3.2.0

Usage
-----
  python fig_sos.py

Font Notes
----------
  Requires a local LaTeX installation for Type 1 fonts (text.usetex=True).
  If LaTeX is unavailable, set text.usetex=False and use ghostscript post-
  processing for IEEE PDF eXpress compliance:
    gs -dBATCH -dNOPAUSE -sDEVICE=pdfwrite -dEmbedAllFonts=true \\
       -sOutputFile=out.pdf fig_sos_convergence.pdf
"""

import numpy as np
import cvxpy as cp
from math import comb
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'text.usetex':          True,
    'font.family':          'serif',
    'font.serif':           ['Computer Modern Roman'],
    'font.size':             8,
    'axes.titlesize':        8,
    'axes.labelsize':        8,
    'xtick.labelsize':       7,
    'ytick.labelsize':       7,
    'legend.fontsize':       7,
    'text.latex.preamble':   r'\usepackage{amsmath,amssymb}',
})

# ============================================================
# Moment indexing
# ============================================================

def moment_list_and_dict(r):
    """All (a,b,c) with a+b+c <= 2r, in lex order.  Returns (list, dict)."""
    mlist = []
    for total in range(2 * r + 1):
        for a in range(total + 1):
            for b in range(total - a + 1):
                c = total - a - b
                mlist.append((a, b, c))
    return mlist, {m: i for i, m in enumerate(mlist)}


def basis_up_to(deg):
    """Monomials (a,b,c) with a+b+c <= deg."""
    basis = []
    for total in range(deg + 1):
        for a in range(total + 1):
            for b in range(total - a + 1):
                c = total - a - b
                basis.append((a, b, c))
    return basis


def moment_matrix(m_var, idx, r):
    """Moment matrix M_r."""
    basis = basis_up_to(r)
    n = len(basis)
    M = np.zeros((n, n), dtype=object)
    for i, ai in enumerate(basis):
        for j, aj in enumerate(basis):
            key = (ai[0]+aj[0], ai[1]+aj[1], ai[2]+aj[2])
            M[i, j] = m_var[idx[key]] if key in idx else 0.0
    return cp.bmat([[cp.reshape(M[i, j], (1, 1)) for j in range(n)]
                    for i in range(n)])


def localizing_matrix(m_var, idx, g_terms, r_minus_d):
    """Localizing matrix for polynomial g = sum coeff*monomial."""
    if r_minus_d < 0:
        return None
    basis = basis_up_to(r_minus_d)
    n = len(basis)
    M = np.zeros((n, n), dtype=object)
    for i, ai in enumerate(basis):
        for j, aj in enumerate(basis):
            entry = 0
            for coeff, delta in g_terms:
                key = (ai[0]+aj[0]+delta[0],
                       ai[1]+aj[1]+delta[1],
                       ai[2]+aj[2]+delta[2])
                entry = entry + (coeff * m_var[idx[key]]
                                 if key in idx else 0.0)
            M[i, j] = entry
    return cp.bmat([[cp.reshape(M[i, j], (1, 1)) for j in range(n)]
                    for i in range(n)])


# ============================================================
# Dynamics constraints for x_{t+1} = x_t^2 + u_t
# ============================================================

def dyn_constraints(m_var, idx, r):
    """
    For k=1,...,r: m_{0,0,k} = sum_{j=0}^k C(k,j) * m_{2(k-j),j,0}.
    Returns list of CVXPY equalities.
    """
    cons = []
    for k in range(1, r + 1):
        lhs = (0, 0, k)
        if lhs not in idx:
            continue
        rhs = sum(comb(k, j) * m_var[idx[(2*(k-j), j, 0)]]
                  for j in range(k+1)
                  if (2*(k-j), j, 0) in idx)
        cons.append(m_var[idx[lhs]] == rhs)
    return cons


# ============================================================
# Build and solve SDP relaxation
# ============================================================

def build_sdp(m_var, idx, r):
    """Return list of constraints for M_B^(r) (no objective)."""
    cons = [m_var[idx[(0, 0, 0)]] == 1.0]
    cons += dyn_constraints(m_var, idx, r)
    # Moment matrix
    cons.append(moment_matrix(m_var, idx, r) >> 0)
    # Localizing: 1 - x_t^2 >= 0
    g1 = [(1.0, (0,0,0)), (-1.0, (2,0,0))]
    Lg1 = localizing_matrix(m_var, idx, g1, r - 1)
    if Lg1 is not None:
        cons.append(Lg1 >> 0)
    # Localizing: 1 - u_t^2 >= 0
    g2 = [(1.0, (0,0,0)), (-1.0, (0,2,0))]
    Lg2 = localizing_matrix(m_var, idx, g2, r - 1)
    if Lg2 is not None:
        cons.append(Lg2 >> 0)
    # Localizing: 1 - x_{t+1}^2 >= 0
    g3 = [(1.0, (0,0,0)), (-1.0, (0,0,2))]
    Lg3 = localizing_matrix(m_var, idx, g3, r - 1)
    if Lg3 is not None:
        cons.append(Lg3 >> 0)
    return cons


# ============================================================
# Boundary tracing in cross-moment (E[x_t u_t], E[x_{t+1}]) space
# ============================================================

def trace_boundary_cross(r, n_angles=72):
    """
    For each angle theta, maximize cos(theta)*m_{110} + sin(theta)*m_{001}
    subject to M_B^(r) constraints.  Returns (n_angles, 2) array of
    (E[x_t*u_t], E[x_{t+1}]) boundary points.

    The cross-moment index (1,1,0) represents E[x_t * u_t] and is present
    for all r >= 1 (total degree 2 <= 2*r for r>=1).
    """
    mlist, idx = moment_list_and_dict(r)
    N = len(mlist)
    pts = []
    for theta in np.linspace(0, 2*np.pi, n_angles, endpoint=False):
        m_var = cp.Variable(N)
        obj = (np.cos(theta) * m_var[idx[(1,1,0)]]
               + np.sin(theta) * m_var[idx[(0,0,1)]])
        cons = build_sdp(m_var, idx, r)
        prob = cp.Problem(cp.Maximize(obj), cons)
        try:
            prob.solve(solver=cp.SCS, verbose=False, eps=1e-4,
                       max_iters=5000)
            if prob.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
                v1 = float(m_var[idx[(1,1,0)]].value)
                v2 = float(m_var[idx[(0,0,1)]].value)
                pts.append([v1, v2])
        except Exception:
            pass
    return np.array(pts) if pts else np.zeros((0, 2))


def sort_boundary(pts):
    """Sort boundary points by polar angle around centroid."""
    if len(pts) < 3:
        return pts
    cx, cy = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    order = np.argsort(angles)
    return np.vstack([pts[order], pts[order[0]]])


def shoelace_area(pts):
    """Area of convex polygon via shoelace formula."""
    if len(pts) < 3:
        return 0.0
    s = sort_boundary(pts)
    x, y = s[:-1, 0], s[:-1, 1]
    return 0.5 * float(np.abs(
        np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


# ============================================================
# True trajectories and true feasible boundary
# ============================================================

def sample_true_trajectories(n=500, seed=42):
    """Sample (x_t, u_t) ~ U(-1,1)^2; compute x_{t+1}; filter x_{t+1} in [-1,1].
    Returns (xt, ut, xtp1)."""
    rng = np.random.default_rng(seed)
    xt_all = rng.uniform(-1, 1, 4 * n)
    ut_all = rng.uniform(-1, 1, 4 * n)
    xtp1_all = xt_all**2 + ut_all
    mask = (xtp1_all >= -1.0) & (xtp1_all <= 1.0)
    xt = xt_all[mask][:n]
    ut = ut_all[mask][:n]
    xtp1 = xtp1_all[mask][:n]
    return xt, ut, xtp1


def true_cross_boundary(n_angles=72, n_grid=100):
    """
    True feasible boundary in (x_t*u_t, x_{t+1}) cross-moment space.
    Computes the convex hull via support-function maximization over a
    dense grid of feasible (a, b) = (x_t, u_t) pairs.
    """
    a_vals = np.linspace(-1, 1, n_grid)
    b_vals = np.linspace(-1, 1, n_grid)
    A, B = np.meshgrid(a_vals, b_vals)
    feasible = (A**2 + B >= -1) & (A**2 + B <= 1)
    cross_x = (A * B)[feasible]
    cross_y = (A**2 + B)[feasible]
    cross_pts = np.stack([cross_x, cross_y], axis=1)

    boundary = []
    for theta in np.linspace(0, 2*np.pi, n_angles, endpoint=False):
        vals = np.cos(theta)*cross_pts[:, 0] + np.sin(theta)*cross_pts[:, 1]
        best = np.argmax(vals)
        boundary.append(cross_pts[best])
    return sort_boundary(np.array(boundary))


# ============================================================
# Main
# ============================================================

def main():
    print("Sampling true trajectories...")
    xt, ut, xtp1 = sample_true_trajectories(n=500)

    print("Computing true feasible boundary in cross-moment space...")
    true_cross_bnd = true_cross_boundary(n_angles=72, n_grid=200)

    linestyles = [':',   '--',  '-']
    linewidths = [1.0,   1.0,   1.5]
    labels = [r'$\mathcal{M}_{\mathcal{B}}^{(1)}$',
              r'$\mathcal{M}_{\mathcal{B}}^{(2)}$',
              r'$\mathcal{M}_{\mathcal{B}}^{(3)}$']
    area_vals = []
    cross_bnd_list = []

    for r in [1, 2, 3]:
        print(f"Tracing cross-moment boundary for r={r}...")
        cbnd = trace_boundary_cross(r, n_angles=72)
        cross_bnd_list.append(cbnd)
        area = shoelace_area(cbnd)
        area_vals.append(area)
        print(f"  r={r}: cross_bnd={len(cbnd)} pts, cross_area={area:.4f}")

    print(f"Areas: r=1: {area_vals[0]:.3f}, r=2: {area_vals[1]:.3f},"
          f" r=3: {area_vals[2]:.3f}")

    # ===== Single-panel figure =====
    fig, ax = plt.subplots(1, 1, figsize=(3.3, 2.8), dpi=300)

    # Scatter of true trajectory points in cross-moment coordinates
    ax.scatter(xt * ut, xtp1,
               s=9, c='gray', alpha=0.4, linewidths=0,
               zorder=1, label='True trajectories')
    # True feasible boundary in cross-moment space
    ax.plot(true_cross_bnd[:, 0], true_cross_bnd[:, 1],
            'k-', linewidth=1.0, zorder=2, label='True boundary')

    # Draw r=3 first, r=1 last so outer curves appear on top.
    for k, (bnd, ls, lw, lab) in enumerate(
            zip(cross_bnd_list, linestyles, linewidths, labels)):
        if len(bnd) >= 3:
            bnd_sorted = sort_boundary(bnd)
            ax.plot(bnd_sorted[:, 0], bnd_sorted[:, 1],
                    linestyle=ls, color='blue', linewidth=lw,
                    zorder=5 - k, label=lab)

    ax.set_xlabel(r'$\mathbb{E}[x_t u_t]$')
    ax.set_ylabel(r'$\mathbb{E}[x_{t+1}]$')
    ax.legend(loc='upper right', fontsize=7, framealpha=0.8,
              handlelength=1.5, ncol=1)
    ax.grid(True, linewidth=0.35, alpha=0.45)

    plt.tight_layout(pad=0.3)
    out = '/Users/victormpreciado/Desktop/cdc_willems/fig_sos_convergence.pdf'
    plt.savefig(out, dpi=300, bbox_inches='tight')
    print(f"\nFigure saved to {out}")
    plt.close()


if __name__ == '__main__':
    main()
