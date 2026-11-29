# Noise and dephasing

## Filter functions

Let a qubit frequency fluctuate as $\omega_q + \xi(t)$, where $\xi$ is a stationary
Gaussian process with two-sided spectrum $S(\omega)$. A sequence of ideal $\pi$ pulses
flips the sign $y(t)=\pm1$ of the accumulated phase
$\varphi = \int_0^t y(t')\xi(t')dt'$, and the coherence decays as
$\langle e^{-i\varphi}\rangle = e^{-\chi(t)}$ with

$$
\chi(t) = \frac12\int_{-\infty}^{\infty}\frac{d\omega}{2\pi}\, S(\omega)\,|\tilde F(\omega)|^2,
\qquad \tilde F(\omega) = \int_0^t y(t')e^{i\omega t'}dt'.
$$

For Ramsey, $|\tilde F|^2 = 4\sin^2(\omega t/2)/\omega^2$. For the Hahn echo,
$|\tilde F|^2 = 16\sin^4(\omega t/4)/\omega^2$. Two limits serve as checks:

* white noise, $S=\gamma$, gives $\chi = \gamma t/2$, i.e. $\Gamma_\varphi = S(0)/2$;
* quasi-static noise of variance $\sigma^2$ gives $\chi = \sigma^2t^2/2$, a Gaussian
  decay that the echo refocuses.

{func}`~mesoq.noise.dephasing_exponent` evaluates the integral on a mixed log-linear
grid. The fast oscillations beyond a few hundred filter periods are replaced by their
average.

## 1/f noise from telegraph fluctuators

A symmetric telegraph process of amplitude $a$ and switching rate $\gamma$ has the
correlation function $a^2e^{-2\gamma|\tau|}$, hence a Lorentzian spectrum. Summing $N$
independent fluctuators with a log-uniform distribution of rates between
$\gamma_\mathrm{min}$ and $\gamma_\mathrm{max}$ gives (Dutta-Horn)

$$
S(\omega) \simeq \frac{\pi N a^2}{|\omega|\,\ln(\gamma_\mathrm{max}/\gamma_\mathrm{min})}
\quad\text{for}\quad 2\gamma_\mathrm{min}\ll|\omega|\ll 2\gamma_\mathrm{max}.
$$

## Thermal baths

The ohmic spectrum
$S(\omega) = \eta\,\omega\,e^{-|\omega|/\omega_c}/(1-e^{-\omega/T})$ equals
$J(\omega)(n_\mathrm{th}+1)$ at positive frequencies (emission) and
$J(|\omega|)n_\mathrm{th}$ at negative frequencies (absorption). It therefore obeys
detailed balance.
