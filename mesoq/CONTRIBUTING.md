# Contributing to mesoq

Thank you for your interest! Bug reports, physics checks and pull requests are welcome.

## Workflow

1. Fork the repository and create a branch.
2. `cd mesoq && pip install -e ".[dev]" && pre-commit install`.
3. Make your change. **Every new feature needs a test that compares it with an analytic
   or published result**, not only a smoke test.
4. Run the checks locally:

   ```bash
   pytest --cov=mesoq            # coverage must stay >= 90 %
   mypy                          # strict mode
   ruff check src tests && ruff format --check src tests
   pytest --nbmake notebooks     # if you touched the tutorials
   ```

5. Add an entry to `CHANGELOG.md` and open a pull request.

## Style

* Public functions are fully typed and have NumPy-style docstrings with the governing
  equation in LaTeX and, where possible, a doctest.
* Use ħ = 1 and the conventions listed in `docs/installation.md`.
* Keep the core dependent on NumPy and SciPy only; anything else is an optional extra.

## Releasing (maintainers)

Bump `src/mesoq/__about__.py`, update the changelog, then push a tag `mesoq-vX.Y.Z`.
The `mesoq release` workflow builds the distributions and publishes them to PyPI through
trusted publishing.
