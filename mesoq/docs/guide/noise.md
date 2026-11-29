# Realistic noise

`mesoq.noise` describes decoherence at three levels of detail.

**Markovian models.** {class}`~mesoq.NoiseModel` converts $T_1$, $T_2$ and $n_\mathrm{th}$ into
collapse operators for any lowering operator (a qubit's `sigmam`, a cavity's `destroy`).

**Spectral densities.** The available spectra are {class}`~mesoq.noise.WhiteNoise`,
{class}`~mesoq.noise.Lorentzian`, {class}`~mesoq.noise.Ohmic` (with detailed balance at
temperature $T$) and {class}`~mesoq.noise.OneOverF`. Spectra can be added together. They
feed

* {func}`~mesoq.brsolve`, for relaxation at the system's transition frequencies, and
* {func}`~mesoq.noise.dephasing_exponent` and {func}`~mesoq.noise.coherence_decay`, for
  Gaussian pure dephasing under Ramsey, Hahn-echo, CPMG or custom pulse sequences
  ({func}`~mesoq.noise.filter_function`).

**Stochastic processes.** {class}`~mesoq.noise.OrnsteinUhlenbeck`,
{class}`~mesoq.noise.RandomTelegraph` and {class}`~mesoq.noise.TelegraphEnsemble`
(including a Dutta-Horn 1/f construction) are sampled exactly. Their `spectrum()` method
returns the matching analytic PSD, and {func}`~mesoq.noise.simulate_coherence` checks the
filter-function predictions by Monte Carlo. This matters for telegraph noise, which is
not Gaussian.

**Quantum channels.** Kraus forms of amplitude damping, phase damping, depolarising and
thermal $T_1/T_2$ relaxation are available, together with
{func}`~mesoq.noise.kraus_to_super`, {func}`~mesoq.noise.choi_matrix` and
{func}`~mesoq.noise.is_cptp`.
