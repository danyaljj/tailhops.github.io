"""Keep the default test suite offline.

Tests marked `network` (HF Hub / infini-gram / Wikipedia) or `model` (needs a
downloaded model) are skipped unless explicitly opted in, so `pytest` runs pure
and offline by default. Opt in with the flags or the env vars:

    pytest --run-network            # or COMPTAIL_RUN_NETWORK=1
    pytest --run-model              # or COMPTAIL_RUN_MODEL=1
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
