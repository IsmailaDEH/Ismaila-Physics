# Bosonic cat qubits

The cat states $|\mathcal C_\pm\rangle\propto|\alpha\rangle\pm|-\alpha\rangle$ are
parity eigenstates. They span a qubit whose logical states $|\pm\alpha\rangle$ are
well separated in phase space.

## Two-photon dissipation

The engineered jump operator $L_2=\sqrt{\kappa_2}(a^2-\alpha^2)$ annihilates both
$|\pm\alpha\rangle$, so the whole cat manifold is invariant (Mirrahimi *et al.* 2014).
Adding single-photon loss $\sqrt{\kappa_1}\,a$ produces two kinds of error:

* **phase flips**: every lost photon flips the parity, which gives
  $\Gamma_Z\simeq 2\kappa_1|\alpha|^2$ as the parity relaxation rate;
* **bit flips**: tunnelling between the two wells is suppressed exponentially,
  $\Gamma_X\propto e^{-2|\alpha|^2}$ (Lescanne *et al.*, Nat. Phys. 16, 509 (2020)).

{meth}`~mesoq.bosonic.TwoPhotonDissipation.rates` reads both rates from the four slowest
eigenvalues of the Liouvillian: $0$, then $-\Gamma_X$, then $-\Gamma_Z$ twice. The next
eigenvalue gives the confinement gap $\sim\kappa_2|\alpha|^2$.

## Kerr cat

$H = -Ka^{\dagger2}a^2+\epsilon_2(a^{\dagger2}+a^2)
= -K(a^{\dagger2}-\alpha^{*2})(a^2-\alpha^2)+\epsilon_2^2/K$, with
$\alpha=\sqrt{\epsilon_2/K}$. The two cats are therefore exactly degenerate eigenstates
(Puri *et al.* 2017; Grimm *et al.*, Nature 584, 205 (2020)).

## Decoherence of a free cat

Under pure loss, $\dot\rho=\kappa\mathcal D[a]\rho$, the fringes of the Wigner function
decay as $\exp[-2|\alpha|^2(1-e^{-\kappa t})]\approx e^{-2\kappa|\alpha|^2t}$. This is
$2|\alpha|^2$ times faster than the amplitude decay and illustrates the fragility of
macroscopic superpositions.
