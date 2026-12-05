"""Keep test scratch inside the portable project, including on a fresh unzip."""
from pathlib import Path


def pytest_configure(config):
    scratch = config.getoption('basetemp')
    if scratch:
        Path(scratch).resolve().parent.mkdir(parents=True, exist_ok=True)
