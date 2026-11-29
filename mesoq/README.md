# mesoq

**Mesoscopic quantum transport and open-system dynamics with realistic noise.**

[![CI](https://github.com/IsmailaDEH/Ismaila-Physics/actions/workflows/mesoq-ci.yml/badge.svg)](https://github.com/IsmailaDEH/Ismaila-Physics/actions/workflows/mesoq-ci.yml)
[![docs](https://github.com/IsmailaDEH/Ismaila-Physics/actions/workflows/mesoq-docs.yml/badge.svg)](https://ismailadeh.github.io/Ismaila-Physics/)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![typed](https://img.shields.io/badge/typing-mypy%20--strict-informational)
![license](https://img.shields.io/badge/license-MIT-green)

`mesoq` is a typed, modular Python library built on NumPy and SciPy. It covers two areas:

| Area | What you get |
|---|---|
| **Open quantum systems** | Lindblad (`mesolve`), quantum jumps (`mcsolve`), Bloch-Redfield (`brsolve`), steady states, correlation functions and emission spectra |
| **Realistic noise** | white, Lorentzian, ohmic (detailed balance) and 1/f spectra; Ramsey, echo and CPMG filter functions; telegraph and Ornstein-Uhlenbeck processes; T1/T2 models; Kraus channels |
| **Bosonic cat qubits** | cat states, two-photon-dissipation and Kerr cats, bit-flip and phase-flip rates from the Liouvillian spectrum, Wigner and Husimi functions |
| **Mesoscopic transport** | tight-binding builder, leads (Bloch modes or Sancho-Rubio), sparse and recursive Green's functions, Landauer-Büttiker, disorder, QPCs, Aharonov-Bohm rings |

```bash
pip install mesoq            # numpy + scipy only
pip install "mesoq[viz]"     # + matplotlib helpers
```

```python
import numpy as np
import mesoq as mq
import mesoq.transport as tr

# Damped Rabi oscillations of a qubit with T1 = 20 and T2 = 10
res = mq.mesolve(0.5 * mq.sigmax(), mq.basis(2, 0), np.linspace(0, 50, 501),
                 mq.NoiseModel(T1=20.0, T2=10.0).collapse_ops(), {"z": mq.sigmaz()})

# Exponentially biased noise of a dissipative cat qubit
rates = mq.bosonic.TwoPhotonDissipation(N=30, alpha=2.0, kappa_2=1.0, kappa_1=1e-3).rates()
rates.bit_flip, rates.phase_flip          # ~1e-8 and ~8e-3

# Conductance quantisation of a saddle-point QPC, compared with Büttiker (1990)
qpc = tr.systems.qpc(width=60, length=60, V0=0.4, omega_x=0.08, omega_y=0.16)
tr.transmission(qpc, 0.9), tr.buttiker_qpc(0.9, 0.4, 0.08, 0.16)   # (3.02, 3.01)
```

## Tutorials that reproduce known results

| Notebook | Result |
|---|---|
| [01 · Landauer and QPCs](https://github.com/IsmailaDEH/Ismaila-Physics/blob/main/mesoq/notebooks/01_landauer_qpc.ipynb) | staircase $G = N\,(2e^2/h)$ of a ribbon, hard-wall QPC, Büttiker saddle-point formula, thermal smearing |
| [02 · Resonances and localisation](https://github.com/IsmailaDEH/Ismaila-Physics/blob/main/mesoq/notebooks/02_resonances_localisation.ipynb) | Breit-Wigner resonant tunnelling, Aharonov-Bohm $h/e$ oscillations, Anderson localisation versus the Thouless formula |
| [03 · Noisy qubit](https://github.com/IsmailaDEH/Ismaila-Physics/blob/main/mesoq/notebooks/03_noisy_qubit.ipynb) | $T_1$ and Ramsey fits, Redfield relaxation with detailed balance, $1/f$ Ramsey, echo and CPMG checked by Monte Carlo, quantum trajectories |
| [04 · Mollow triplet](https://github.com/IsmailaDEH/Ismaila-Physics/blob/main/mesoq/notebooks/04_mollow_triplet.ipynb) | resonance-fluorescence steady state; triplet half widths $\gamma/2$ and $3\gamma/4$, height ratio $1:3:1$ |
| [05 · Cat qubits](https://github.com/IsmailaDEH/Ismaila-Physics/blob/main/mesoq/notebooks/05_cat_qubits.ipynb) | free-cat decoherence at rate $2\kappa\lvert\alpha\rvert^2$, two-photon stabilisation, exponential bit-flip suppression (Lescanne 2020) |

Every notebook contains `assert` statements against the analytic result, and CI executes
all of them.

## Quality

* **Tests**: pytest, including doctests and property-based tests with hypothesis
  (trace preservation, positivity, CPTP, reciprocity). Coverage is about 99 %, and CI
  fails below 90 %.
* **Typing**: `mypy --strict`. The package ships `py.typed`.
* **Benchmarks** against QuTiP and Kwant, in `benchmarks/`. Every timing is paired with
  an agreement check.
* **Documentation**: Sphinx, with a user guide, theory pages (in LaTeX) and the API
  reference, published as HTML and as a PDF.
* **CI**: GitHub Actions on Linux, macOS and Windows with Python 3.10–3.13. Releases go
  to PyPI through trusted publishing.

## Development

```bash
git clone https://github.com/IsmailaDEH/Ismaila-Physics.git && cd Ismaila-Physics/mesoq
pip install -e ".[dev]"
pytest && mypy && ruff check src tests
make -C docs html latexpdf
python benchmarks/run_benchmarks.py
```

See [CONTRIBUTING.md](https://github.com/IsmailaDEH/Ismaila-Physics/blob/main/mesoq/CONTRIBUTING.md). If you use `mesoq` in published work, please cite
it ([CITATION.cff](https://github.com/IsmailaDEH/Ismaila-Physics/blob/main/mesoq/CITATION.cff)).

## License

MIT © 2026 Ismaila Amadou Deh
