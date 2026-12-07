"""Retrain the model and check the README numbers, so they cannot drift from the code.

Training takes a few seconds on CPU. Runs in a temporary directory so the committed
artifacts in models/ are not overwritten.
"""

from pathlib import Path

import numpy as np
import pytest

from src.model import train_model

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    import os

    cwd = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("run"))
    try:
        _, predictions, test_rul, features = train_model(str(DATA) + "/")
    finally:
        os.chdir(cwd)
    return predictions, test_rul, features


def test_feature_count(trained):
    assert len(trained[2]) == 55


def test_reported_rmse_and_r2(trained):
    predictions, truth, _ = trained
    rmse = float(np.sqrt(np.mean((predictions - truth) ** 2)))
    r2 = 1 - np.sum((truth - predictions) ** 2) / np.sum((truth - truth.mean()) ** 2)
    assert rmse == pytest.approx(18.90, abs=0.05)
    assert r2 == pytest.approx(0.78, abs=0.01)


def test_reported_error_bands(trained):
    error = np.abs(trained[0] - trained[1])
    assert np.mean(error <= 10) == pytest.approx(0.55, abs=0.005)
    assert np.mean(error <= 20) == pytest.approx(0.77, abs=0.005)
