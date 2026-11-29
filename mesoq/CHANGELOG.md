# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [0.1.0] - 2026-11-29

### Added

- `mesoq.core`: immutable `Operator` with dense/CSR storage and subsystem dims, standard
  operators and states, superoperators (column stacking), time-dependent operators.
- `mesoq.dynamics`: `sesolve`, `mesolve` (Runge-Kutta, BDF/Radau, Krylov `expm`),
  `mcsolve` (quantum jumps with event location and reproducible seeds), `brsolve`
  (Bloch-Redfield), `steadystate` (direct, ILU-LGMRES, SVD), `correlation_2op_1t`,
  `spectrum`.
- `mesoq.noise`: white, Lorentzian, ohmic (detailed balance) and 1/f spectra; filter
  functions for Ramsey, echo and CPMG; Ornstein-Uhlenbeck, telegraph and Dutta-Horn 1/f
  processes; `NoiseModel` (T1, T2, n_th); Kraus channels and CPTP checks.
- `mesoq.bosonic`: cat states, two-photon-dissipation and Kerr cat qubits with
  Liouvillian bit-flip and phase-flip rates, Wigner and Husimi functions, negativity.
- `mesoq.transport`: tight-binding `Builder`, leads with Bloch-mode and Sancho-Rubio
  self-energies, sparse and recursive Green's functions, Landauer-Büttiker transmission,
  multi-terminal currents, finite temperature, Anderson disorder, ready-made devices (QPC,
  double barrier, Aharonov-Bohm ring).
- `mesoq.analysis`, `mesoq.interop` (QuTiP), `mesoq.viz` (Matplotlib).
- Five tutorial notebooks, Sphinx documentation (HTML and PDF), benchmarks against
  QuTiP and Kwant, and GitHub Actions CI with PyPI trusted publishing.
