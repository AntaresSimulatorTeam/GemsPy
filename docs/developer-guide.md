# Developer guide

This page provides useful information for contributors on GemsPy-specific local development tasks. The authoritative branching, versioning, CI/CD, and release process shared across all GEMS repositories (including GemsPy) lives in the **[GEMS Developer Guidelines](https://gems-energy.readthedocs.io/en/latest/support/dev-guidelines/)** — read it before any branching, versioning, or release work.

For how expressions are parsed, checked and turned into linopy expressions, and the fast paths of that process, see [AST resolution](developer-guide/ast-resolution.md).

## Install dev requirements

Install dev requirements with `uv sync` (or `pip install -e ".[dev]"` for pip users)

## Linting and formatting

To reformat your code, use this command line: `python -m black src tests && python -m isort --profile black  src, tests`

## Typechecking

To typecheck your code, use this command line: `mypy`

## Documentation

1. To preview the docs on your local machine run `mkdocs serve`.
2. To build the static site for publishing for example on [Read the Docs](https://readthedocs.io) use `mkdocs build`.
3. To flesh out the documentation see [mkdocs guides](https://www.mkdocs.org/user-guide/).
