# Installation

`mesoq` requires Python 3.10 or newer. Its only runtime dependencies are NumPy and SciPy.

```bash
pip install mesoq                 # core library
pip install "mesoq[viz]"          # + Matplotlib helpers
pip install "mesoq[interop]"      # + QuTiP conversions
```

## Development install

The package lives in the `mesoq/` folder of the
[Ismaila-Physics](https://github.com/IsmailaDEH/Ismaila-Physics) repository.

```bash
git clone https://github.com/IsmailaDEH/Ismaila-Physics.git
cd Ismaila-Physics/mesoq
pip install -e ".[dev]"
pre-commit install

pytest                              # tests + doctests, coverage >= 90 % enforced in CI
mypy                                # strict type checking
ruff check src tests && ruff format --check src tests
pytest --nbmake notebooks           # execute the tutorials
python benchmarks/run_benchmarks.py # timings against QuTiP / Kwant
make -C docs html latexpdf          # HTML and PDF documentation
```

## Units and conventions

* Dynamics uses $\hbar = 1$: energies and angular frequencies share one unit, and times
  use its inverse.
* Qubit states follow QuTiP: `basis(2, 0)` is the $+1$ eigenstate of `sigmaz()`, and
  `sigmam() = |1⟩⟨0|`. With $H = \tfrac{\omega}{2}\sigma_z$, `basis(2, 0)` is therefore
  the excited state.
* Density matrices are vectorised by column stacking, so
  $\mathrm{vec}(AXB) = (B^T\otimes A)\,\mathrm{vec}(X)$.
* Transport energies are in units of the hopping $t$. Conductances are in units of
  $2e^2/h$ (spin-degenerate channels).
