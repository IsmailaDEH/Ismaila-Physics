# Open quantum systems

## Lindblad master equation

For a system weakly coupled to a memoryless environment, the reduced density matrix
obeys the Gorini-Kossakowski-Sudarshan-Lindblad equation

$$
\dot\rho = \mathcal L\rho = -i[H,\rho] + \sum_k \Big( c_k\rho c_k^\dagger - \tfrac12\{c_k^\dagger c_k,\rho\}\Big).
$$

This generator gives the most general completely positive, trace-preserving Markovian
semigroup. With column stacking it becomes the matrix

$$
\hat{\mathcal L} = -i\,(I\otimes H - H^T\otimes I)
+ \sum_k \Big[ c_k^*\otimes c_k - \tfrac12 I\otimes c_k^\dagger c_k - \tfrac12 (c_k^\dagger c_k)^T\otimes I \Big].
$$

{func}`~mesoq.mesolve` integrates $\dot{\vec\rho} = \hat{\mathcal L}(t)\vec\rho$ with
adaptive Runge-Kutta or BDF schemes, or with the Krylov action of
$e^{\hat{\mathcal L}t}$ (`method="expm"`). Writing $T_1 = 1/\Gamma_1$ and
$T_2 = (\Gamma_1/2 + \Gamma_\varphi)^{-1}$, the {class}`~mesoq.NoiseModel` collapse
operators reproduce the Bloch equations

$$
\dot{\langle\sigma_x\rangle} = -\omega\langle\sigma_y\rangle - \langle\sigma_x\rangle/T_2,\qquad
\dot{\langle\sigma_z\rangle} = -(\langle\sigma_z\rangle - \sigma_z^\mathrm{eq})/T_1 .
$$

## Quantum trajectories

The Lindblad evolution is the ensemble average of stochastic pure-state trajectories.
Between jumps, each trajectory evolves under
$H_\mathrm{eff} = H - \tfrac i2\sum_k c_k^\dagger c_k$. A jump happens when
$\lVert\psi\rVert^2$ falls below a uniform random number $r$, and channel $k$ is chosen
with probability $\propto\lVert c_k\psi\rVert^2$. {func}`~mesoq.mcsolve` locates the
jump times with event detection, so the scheme has no first-order time-step error.

## Bloch-Redfield equation

For a coupling $H_I = \sum_k A_k\otimes B_k$ to baths with spectra
$S_k(\omega)=\int d\tau\,e^{i\omega\tau}\langle B_k(\tau)B_k(0)\rangle$, the Born-Markov
approximation in the eigenbasis $H|a\rangle = E_a|a\rangle$ gives

$$
\dot\rho_{ab} = -i\omega_{ab}\rho_{ab} + \sum_{cd} R_{abcd}\,\rho_{cd},
$$

$$
R_{abcd} = \sum_k \Big[ A_{ac}A_{db}\tfrac12\big(S_k(\omega_{ca})+S_k(\omega_{db})\big)
- \tfrac12\delta_{bd}\sum_n A_{an}A_{nc}S_k(\omega_{cn})
- \tfrac12\delta_{ac}\sum_n A_{dn}A_{nb}S_k(\omega_{dn})\Big].
$$

With `secular=True`, the terms that oscillate at $|\omega_{ab}-\omega_{cd}|$ larger than
a fraction of the smallest level spacing are dropped. For a qubit with $A=\sigma_x$, the
relaxation rate is $\Gamma_1 = S(\omega_q)$. When the spectrum obeys detailed balance,
$S(-\omega) = e^{-\omega/T}S(\omega)$, the steady state is the Gibbs state.

## Quantum regression and emission spectra

For $\tau \ge 0$,
$\langle A(t+\tau)B(t)\rangle = \mathrm{tr}[A\,e^{\mathcal L\tau}(B\rho(t))]$. The
stationary spectrum is obtained from a linear solve rather than a Fourier transform:

$$
S(\omega) = -2\,\mathrm{Re}\,\mathrm{tr}\big[A(\mathcal L - i\omega)^{-1}(B\rho_\mathrm{ss})\big].
$$

The stationary mode is projected out, which removes the elastic peak and keeps the solve
regular at $\omega=0$. For resonance fluorescence with $\Omega\gg\gamma$, the result is
the **Mollow triplet**: three peaks at $0$ and $\pm\Omega$, with half widths at half
maximum $\gamma/2$ and $3\gamma/4$, heights in the ratio $1:3:1$ and integrated weights
in the ratio $1:2:1$.
