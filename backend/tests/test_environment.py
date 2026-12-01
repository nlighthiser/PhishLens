import importlib

import pytest


REQUIRED_MODULES = [
    # Machine learning
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "joblib",
    "skops",
    "lightgbm",
    "xgboost",
    "matplotlib",
    "seaborn",

    # Backend
    "fastapi",
    "uvicorn",
    "pydantic",
    "pydantic_settings",
    "requests",
    "httpx",
    "dotenv",
    "sqlalchemy",
    "alembic",
    "cachetools",
    "tenacity",

    # Cybersecurity
    "tldextract",
    "dns",
    "rapidfuzz",
    "idna",
    "bs4",
    "cryptography",
    "whois",

    # Testing and security
    "pytest",
    "pytest_cov",
    "pytest_asyncio",
    "bandit",
    "pip_audit",
    "mypy",
    "pre_commit",

    # Python standard library
    "sqlite3",
    "email",
    "ipaddress",
    "urllib.parse",
    "hashlib",
    "ssl",
]


@pytest.mark.parametrize("module_name", REQUIRED_MODULES)
def test_required_module(module_name):
    module = importlib.import_module(module_name)
    assert module is not None
