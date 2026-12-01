# PhishLens Development Environment

## Backend Requirements

- Ubuntu 24.04 LTS
- Python 3.12
- Git
- Python virtual environment support

## Environment Setup

Create a virtual environment from the project root:

```bash
python3 -m venv .venv
```

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Upgrade Python package management tools:

```bash
python -m pip install --upgrade pip setuptools wheel
```

Install project dependencies when the requirements file is available:

```bash
python -m pip install -r requirements.txt
```

## Security

The virtual environment, credentials, private configuration files, raw datasets, and locally generated model files are excluded from version control.

## Deactivation

To exit the virtual environment:

```bash
deactivate
```
