# HyperMRI contributor rules for coding agents

These rules apply to the whole repository and to every coding agent (Claude
Code reads them through `CLAUDE.md`). The full policy is in `CONTRIBUTING.md`
and `docs/source/development/setup.rst`.

## Setup, once after cloning

```sh
pip install -e ".[dev,docs]"
pre-commit install
git config --local hypermri.testPython "$(python -c 'import sys; print(sys.executable)')"
```

## Before every commit

Run these from the repository root and fix every reported problem:

```sh
ruff check --fix src tests scripts
ruff format src tests scripts
python scripts/hooks/validate_dependencies.py
python scripts/hooks/run_tests.py
```

- Never commit with `--no-verify`. The pre-commit hooks run Ruff and the unit
  tests; run the dependency check yourself.
- Ruff is the only linter and formatter. Do not add Black, isort or flake8.
- After changing documentation, also run
  `sphinx-build -E -a -b html docs/source docs/_build/html -W --keep-going`.

## Branches and pull requests

- Branch from the current `develop`.
- Rebase on `develop` before opening a pull request, and open it against
  `develop`, never `main`.
- To update a feature branch, never merge `develop` or `main` into it: rebase
  it on `develop` and push with `git push --force-with-lease`. Force-push only
  your own feature branches, never `develop` or `main`.

## Code

- Every public module, class, function and method has a NumPy-style
  docstring: a one-line summary, every parameter, the result and the expected
  exceptions, with units and array dimensions where they apply.
- Add focused tests for every changed behaviour and a regression test for
  every fixed defect.
- Preserve numerical results unless the change is an intended scientific
  change; state its reference and tolerance in the pull request.
- Never add patient data, identifying scanner metadata, credentials or
  uncleared research data.
