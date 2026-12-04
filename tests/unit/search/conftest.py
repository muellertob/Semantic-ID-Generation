"""Fixtures shared by the search tests; the run-file builders are plain functions in builders.py."""
import optuna
import pytest


@pytest.fixture(autouse=True)
def quiet_optuna():
    # Optuna logs an INFO line per created study and per told trial; the tests check warnings by their logger
    optuna.logging.set_verbosity(optuna.logging.WARNING)
