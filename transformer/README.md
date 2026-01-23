# Transformer Project

Minimal setup guide for the Transformer implementation project.

## Prerequisites
- **Python 3.10** (Recommend installing via Conda if on macOS)
- **Poetry** (version 2.0+)

## Installation
Install the dependencies defined in `pyproject.toml`:
```bash
poetry install
```

## Activating the Environment
To start working, activate the virtual environment. You need to do this for every new terminal session.

```bash
source .venv/bin/activate
```

## Running Code
Once activated, you can run tests or scripts directly:

```bash
pytest
# or
python src/main.py
```

Alternatively, run commands without explicit activation:
```bash
poetry run pytest
```
