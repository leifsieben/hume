# Development

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest tests -q
```

Building from source requires a C++17 compiler. The extension has no BLAS, LAPACK or RDKit
link-time dependency. Its inputs come from the installed RDKit Python package.

The repository layout is:

- `src/molhume/`: public Python API, column sets and RDKit extraction.
- `src/mol_hume/`: compatibility import alias.
- `src/hume_core/`: C++ calculations, bindings and bundled parameter/query tables.
- `tests/`: API, reader, batching, threading and numerical regression tests.
- `tools/platform_drift.py`: report differences from the numerical reference fixture.

The 200-molecule fixture is a regression baseline, not a proof of every descriptor definition.
The reference environment can be installed with `python -m pip install -c constraints.txt -e '.[test]'`.
CI tests both the reference RDKit and the current release. Reader tests compare extracted data
with live RDKit accessors, independently of the stored numerical fixture.

Column names and ordering are part of the public interface. Preserve frozen column sets and
add regression coverage before changing calculations. The archive branch retains table
generators, reference implementations and the larger scientific verification corpus/tooling.

## Releases

Update the version in `pyproject.toml` and describe the changes in the release notes. The `wheels` workflow
can build and test without publication through `workflow_dispatch`. A `v*` tag builds the
release matrix, verifies wheel coverage, and publishes through PyPI Trusted Publishing.
