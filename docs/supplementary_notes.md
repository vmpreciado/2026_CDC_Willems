# Supplementary Notes
## Behavioral Systems via Occupation Measures
### Victor M. Preciado, CDC 2026

---

## 1. Extended Proof of Theorem 2 (Convexity and Closedness)

The full proof of Theorem 2 is given in the paper. Here we briefly discuss the role of the two key topological ingredients.

**Polish spaces.** The theorem assumes that the state, input, and output spaces X, U, Y are Polish (completely metrizable and separable topological spaces). This ensures that the space of Borel probability measures P(Z^T) is itself Polish under the topology of weak convergence, and that Prokhorov's theorem applies: a family of probability measures on a Polish space is relatively compact if and only if it is tight. All closed subsets of R^n are Polish, so the assumption is satisfied for all practical compact or closed constraint sets.

**Portmanteau theorem and closed constraints.** In the closedness argument, the output constraint requires showing that the limiting measure mu satisfies the output consistency condition pi_t(Gamma_h) = 1, where Gamma_h = {(x,u,y) : y = h(x,u)} is a closed set (under continuity of h). The Portmanteau theorem states that weak convergence mu^k -> mu implies limsup mu^k(F) <= mu(F) for all closed sets F, hence limsup mu^k(Gamma_h^c) <= mu(Gamma_h^c). Since each mu^k satisfies mu^k(Gamma_h) = 1, equivalently mu^k(Gamma_h^c) = 0, the Portmanteau bound gives mu(Gamma_h^c) = 0, i.e., mu(Gamma_h) = 1.

---

## 2. Slater Condition and Infinite-Dimensional LP Duality

The strong duality result (Theorem 3) requires a Slater condition: the existence of a strictly feasible point for the measure LP (eq. 3 in the paper). A natural way to construct such a point is via a stochastic perturbation of the deterministic dynamics. Specifically, given the dynamics x_{t+1} = f(x_t, u_t), consider the perturbed kernel K_t^eps(x, u, dx') = (1-eps) * delta_{f(x,u)}(dx') + eps * N(f(x,u), sigma^2 I)(dx') for a small eps > 0, where N(m, S) denotes a Gaussian with mean m and covariance S. The induced measure under any admissible control policy is strictly feasible for the perturbed LP, and the LP value converges to the deterministic optimum as eps -> 0. Making this limit rigorous — in particular, establishing uniform convergence of the LP value and the primal-dual solutions in the limit eps -> 0 — requires additional regularity arguments (e.g., equicontinuity of the value functions) and is left for future work.

---

## 3. Algebraic Correspondence: Measure Convex Combinations and Hankel Columns

Willems' Fundamental Lemma states that, for a controllable LTI system with persistently exciting input data, every admissible length-L trajectory lies in the column space of a Hankel data matrix H_L built from a single trajectory of length N >> L. The connection to the behavioral-measure framework is as follows. Each admissible trajectory w^i = (x_t^i, u_t^i, y_t^i)_{t=0}^{L-1} corresponds to a Dirac measure delta_{w^i} in M_B. A convex combination mu = sum_i lambda_i delta_{w^i} with lambda_i >= 0 and sum_i lambda_i = 1 corresponds to the convex hull of the trajectory columns in H_L. The normalization constraint sum_i lambda_i = 1 corresponds to the probability constraint on the mixture measure; it is more restrictive than the unconstrained linear span {H_L g : g in R^N} that appears in the Fundamental Lemma.

Under persistency of excitation, the column span of H_L covers all admissible trajectories, so the induced trajectory family from the unconstrained linear span equals the full behavioral set B_L. The convex hull (with normalization) is a subset of this span, but any particular admissible trajectory w can be recovered as a Dirac mass delta_w, which is an extreme point of M_B. Therefore, both characterizations recover the same trajectory set {w : w in B_L}; the difference is purely in the parameterization. A precise algebraic statement of this equivalence — formalizing the relationship between convex combinations in measure space and unconstrained linear combinations of Hankel columns — is left for future work.

---

## 4. SOS Relaxation: Moment Constraints for r=2 and r=3

For the scalar system x_{t+1} = x_t^2 + u_t, the dynamics-consistency constraint L*mu_t = 0 requires that, for every test function phi, the integral of phi(x_{t+1}) against mu_t equals the integral of phi(x_t^2 + u_t) against mu_t. Taking polynomial test functions phi(x') = x'^k and applying the binomial theorem gives the following explicit moment constraints.

**k=1 (r >= 1):**
  m_{0,0,1} = m_{2,0,0} + m_{0,1,0}
  i.e., E[x_{t+1}] = E[x_t^2] + E[u_t]

**k=2 (r >= 1):**
  m_{0,0,2} = m_{4,0,0} + 2*m_{2,1,0} + m_{0,2,0}
  i.e., E[x_{t+1}^2] = E[x_t^4] + 2*E[x_t^2 u_t] + E[u_t^2]

**k=3 (r >= 2):**
  m_{0,0,3} = m_{6,0,0} + 3*m_{4,1,0} + 3*m_{2,2,0} + m_{0,3,0}
  i.e., E[x_{t+1}^3] = E[x_t^6] + 3*E[x_t^4 u_t] + 3*E[x_t^2 u_t^2] + E[u_t^3]

For r=2, the constraints for k=1 and k=2 are enforced, along with the 10x10 moment matrix M_2(m) >= 0 and 4x4 localizing matrices for each of the three box constraints (1 - x_t^2 >= 0), (1 - u_t^2 >= 0), (1 - x_{t+1}^2 >= 0). For r=3, the constraint for k=3 is added, the moment matrix grows to 20x20, and the localizing matrices grow to 10x10.

---

## 5. Computational Details for fig_sos.py

**Boundary tracing via parametric support-function optimization.**
The boundary of the projected set M_B^(r) in the (E[x_t u_t], E[x_{t+1}]) plane is a convex curve. It is traced by solving, for each of K=72 equally-spaced angles theta_k = 2*pi*k/72 (k = 0, ..., 71), the support-function problem:
  maximize  cos(theta_k) * m_{1,1,0} + sin(theta_k) * m_{0,0,1}
  subject to  m in M_B^(r)
Each problem is a semidefinite program with the moment matrix and localizing matrix constraints from eq. (8) of the paper. The 72 boundary points are then sorted by polar angle around their centroid and connected to form the boundary curve.

**SDP solver settings.**
All SDPs are solved using CVXPY with the SCS (Splitting Conic Solver) backend, with tolerance eps=1e-4 and a maximum of 5000 iterations. SCS is a first-order solver well-suited for moderate-size SDPs; for higher accuracy or larger relaxation orders, the MOSEK solver (commercial, free academic license) can be substituted by changing `solver=cp.SCS` to `solver=cp.MOSEK` in `trace_boundary_cross`.

**Area computation.**
The area of each projected boundary is computed using the shoelace formula applied to the sorted boundary polygon. For a polygon with vertices (x_1, y_1), ..., (x_n, y_n), the signed area is (1/2) |sum_{i=1}^n (x_i * y_{i+1} - y_i * x_{i+1})|, where indices are taken mod n. This yields areas of 3.3303, 3.0841, and 2.7152 for r=1, 2, 3, respectively.

**True boundary computation.**
The true feasible boundary is computed analytically via support-function maximization over a 200x200 grid of (x_t, u_t) pairs, filtered to those satisfying x_{t+1} = x_t^2 + u_t in [-1, 1]. For each angle theta, the point in the grid maximizing the support function is selected.

---

## 6. Chapman-Kolmogorov and the Stochastic Case

For deterministic dynamics x_{t+1} = f(x_t, u_t), the constraint L*mu_t = 0 requires that the x_{t+1}-marginal of mu_t is the pushforward of the (x_t, u_t)-marginal through f. For stochastic dynamics with transition kernel K_t(x, u, E) = P(x_{t+1} in E | x_t = x, u_t = u), the analogous constraint is that the x_{t+1}-marginal rho_{t+1} satisfies the Chapman-Kolmogorov equation:
  rho_{t+1}(E) = integral K_t(x, u, E) d pi_{x_t, u_t #} mu_t(x, u)
for all Borel sets E in X. This is the measure-theoretic statement that the marginal distribution of x_{t+1} is obtained by integrating the transition kernel against the joint distribution of (x_t, u_t).

For this to be well-defined, we require that K_t(x, u, cdot) is a probability kernel (measurable in (x, u) and a probability measure for each fixed (x, u)) and that the noise distribution p_W has finite first moment (to ensure integrability). Under these conditions, the Chapman-Kolmogorov equation is a linear constraint on mu_t, preserving the convex structure of M_B. The case of deterministic dynamics is recovered in the limit where K_t(x, u, cdot) concentrates on the single point f(x, u), i.e., K_t(x, u, cdot) = delta_{f(x,u)}.

---

*These notes are provided for readers who want additional technical detail beyond the 6-page conference version. All results stated here are consistent with the main paper.*
