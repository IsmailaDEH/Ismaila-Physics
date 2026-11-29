# Coherent transport

## Landauer-Büttiker formula

For non-interacting electrons, the linear conductance between two reservoirs is

$$
G = \frac{2e^2}{h}\sum_n T_n(E_F) = \frac{2e^2}{h}\,T(E_F),
$$

where $T_n$ are the eigenvalues of $t^\dagger t$. The Fisher-Lee and Caroli
formula expresses the transmission from lead $q$ to lead $p$ through Green's functions:

$$
T_{pq}(E) = \mathrm{Tr}\big[\Gamma_p\,G^R\,\Gamma_q\,G^A\big],\qquad
G^R = \big[E - H - \textstyle\sum_\ell\Sigma_\ell(E)\big]^{-1},\qquad
\Gamma_\ell = i(\Sigma_\ell-\Sigma_\ell^\dagger).
$$

## Lead self-energies

A lead is a semi-infinite stack of cells with on-site block $H_0$ and outward hopping
$V$. Its Bloch modes $\psi_{n+1}=\lambda\psi_n$ solve the quadratic eigenvalue problem
$V^\dagger\psi_{n-1} + (H_0-E)\psi_n + V\psi_{n+1} = 0$. Keep the $m$ outgoing
solutions: those with $|\lambda|<1$, plus the propagating ones with group velocity
$v = -2\,\mathrm{Im}(\lambda\,\phi^\dagger V\phi) > 0$. Collect them in
$F = \Phi\Lambda\Phi^{-1}$; the self-energy is then

$$
\Sigma = V F .
$$

When $V$ is not invertible, the surface Green's function
$g_s = (E-H_0-Vg_sV^\dagger)^{-1}$ is obtained instead from the Lopez Sancho-Rubio
decimation, which doubles the effective chain length at every iteration, and
$\Sigma = Vg_sV^\dagger$.

For a single chain with hopping $t$, the self-energy is
$\Sigma = (E - i\sqrt{4t^2-E^2})/2$ inside the band.

## Recursive Green's functions

For a layered system, the left-connected Green's functions obey
$g_n = [E - H_n - V_{n-1}^\dagger g_{n-1}V_{n-1}]^{-1}$ and
$G_{n1} = g_nV_{n-1}^\dagger G_{n-1,1}$. The cost is linear in the length of the system
and cubic in its width.

## Known results reproduced in the tutorials

* **Saddle-point QPC** (Büttiker 1990):
  $T_n = [1+e^{-\pi\epsilon_n}]^{-1}$, $\epsilon_n = 2[E - \hbar\omega_y(n+\frac12) - V_0]/\hbar\omega_x$.
* **Resonant tunnelling** through a double barrier: a Breit-Wigner line
  $T(E)\approx\Gamma_L\Gamma_R/[(E-E_r)^2 + (\Gamma_L+\Gamma_R)^2/4]$.
* **Aharonov-Bohm effect**: transmission periodic in the flux with period $h/e$. In a
  two-terminal device, Onsager reciprocity gives $T(\Phi)=T(-\Phi)$.
* **Anderson localisation** in 1D: $\langle\ln T\rangle = -2L/\xi$, with
  $\xi = 24(4t^2-E^2)/W^2$ (Thouless).
