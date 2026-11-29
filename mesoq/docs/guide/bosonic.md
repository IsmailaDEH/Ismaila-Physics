# Bosonic modes and cat qubits

* {func}`~mesoq.bosonic.cat_state` and {func}`~mesoq.bosonic.cat_logical_basis` build
  cat states and the cat-qubit logical states.
* {class}`~mesoq.bosonic.TwoPhotonDissipation` models the dissipative cat
  ($L_2 = \sqrt{\kappa_2}(a^2-\alpha^2)$), and {class}`~mesoq.bosonic.KerrCat` the
  Kerr-parametric oscillator. Both accept single-photon loss, a thermal population and
  dephasing. Both provide `evolve`, `steadystate`, `logical_ops` and `rates`. The last
  method extracts the bit-flip and phase-flip rates, and the stabilisation gap, from the
  Liouvillian spectrum.
* Phase-space functions: {func}`~mesoq.wigner` (an exact Laguerre recursion),
  {func}`~mesoq.husimi_q` and {func}`~mesoq.bosonic.wigner_negativity`.
