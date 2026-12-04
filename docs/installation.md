# Installation

veracle requires Python 3.10 or newer.

## From PyPI

```bash
pip install veracle
```

The only runtime dependency is NumPy.

## From source

```bash
git clone https://github.com/yunusimanov/veracle.git
cd veracle
pip install -e ".[dev]"
```

| Extra | Contents |
| --- | --- |
| `test` | pytest and pytest-cov |
| `lint` | ruff and mypy |
| `docs` | MkDocs, Material theme and mkdocstrings |
| `dev` | all of the above plus nox and pre-commit |

## Checking the installation

```bash
python -c "import veracle; print(veracle.__version__)"
veracle --version
```
