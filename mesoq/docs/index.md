# mesoq

**Mesoscopic quantum transport and open-system dynamics with realistic noise.**

`mesoq` is a small, fully typed Python library built on NumPy and SciPy. It covers two
problems that share a common linear-algebra core:

* **open quantum systems** — Lindblad, quantum-jump and Bloch-Redfield solvers, noise
  spectra (white, Lorentzian, ohmic, 1/f), filter functions for Ramsey, echo and CPMG,
  Kraus channels, and stabilised bosonic cat qubits;
* **coherent transport** — tight-binding scattering regions, semi-infinite leads,
  retarded Green's functions (sparse direct and recursive), and Landauer-Büttiker
  conductances.

```python
import numpy as np
import mesoq as mq

# A driven qubit with T1 = 50, T2 = 30 (units of 1/omega)
H = 0.5 * mq.sigmaz() + 0.1 * mq.sigmax()
noise = mq.NoiseModel(T1=50.0, T2=30.0)
res = mq.mesolve(H, mq.basis(2, 0), np.linspace(0, 200, 401),
                 noise.collapse_ops(), {"z": mq.sigmaz()})

# Conductance quantisation of a quantum point contact
import mesoq.transport as tr
G = tr.conductance(tr.systems.qpc(width=40, length=40, V0=0.3), energies=[0.9])
```

```{toctree}
:maxdepth: 2
:caption: Getting started

installation
quickstart
```

```{toctree}
:maxdepth: 1
:caption: Tutorials

tutorials/01_landauer_qpc
tutorials/02_resonances_localisation
tutorials/03_noisy_qubit
tutorials/04_mollow_triplet
tutorials/05_cat_qubits
```

```{toctree}
:maxdepth: 2
:caption: User guide

guide/core
guide/dynamics
guide/noise
guide/bosonic
guide/transport
```

```{toctree}
:maxdepth: 2
:caption: Theory

theory/open_systems
theory/noise
theory/transport
theory/cats
```

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
benchmarks
changelog
```
