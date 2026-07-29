"""Keep the default test suite offline by skipping `network` / `model` tests unless opted in via
`--run-network` / `--run-model`.
"""

import os

import pytest


def pytest_addoption(parser):
    parser.addoption("--run-network", action="store_true", help="run tests marked `network`")
    parser.addoption("--run-model", action="store_true", help="run tests marked `model`")


def pytest_collection_modifyitems(config, items):
    run_network = config.getoption("--run-network") or os.environ.get("COMPTAIL_RUN_NETWORK")
    run_model = config.getoption("--run-model") or os.environ.get("COMPTAIL_RUN_MODEL")
    skip_network = pytest.mark.skip(reason="needs network; use --run-network")
    skip_model = pytest.mark.skip(reason="needs a model; use --run-model")
    for item in items:
        if "network" in item.keywords and not run_network:
            item.add_marker(skip_network)
        if "model" in item.keywords and not run_model:
            item.add_marker(skip_model)
