"""
Tests for tests/unit/search/builders.py: the run files the search tests build must be the files the code writes.
"""
import json
import os
import socket
from datetime import datetime, timezone

import optuna
import pytest

from search import runner
from search.heartbeat import read_stamp
from search.runner import run_trial
from search.spec import TrialSpec
from tests.unit.search.builders import CONTEXT, make_outcome, make_spec, write_beat, write_trial

T = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)


def test_the_base_spec_is_trial_0_of_phase_a_of_toys_rqvae():
    # the values every search test starts from, in one place
    assert make_spec() == TrialSpec(
        dataset="toys", quantizer="rqvae", phase="A", quantizer_overrides={}, recommender_overrides={},
        quantizer_seed=42, recommender_seed=42, semids_from=None, run_test=False,
        source={"study": "toys/A-rqvae", "trial_number": 0, "retry_of": None})


def test_a_spec_change_keeps_every_other_field():
    assert make_spec(phase="B", semids_from="/s/trial_0003") == TrialSpec(
        dataset="toys", quantizer="rqvae", phase="B", quantizer_overrides={}, recommender_overrides={},
        quantizer_seed=42, recommender_seed=42, semids_from="/s/trial_0003", run_test=False,
        source={"study": "toys/A-rqvae", "trial_number": 0, "retry_of": None})


def test_a_misspelled_spec_field_is_refused():
    # a typo must not leave the base value in place unnoticed
    with pytest.raises(TypeError, match="quantiser_seed"):
        make_spec(quantiser_seed=7)


# | case     | status   | value | failure class | error              | quantizer, recommender, test seconds |
# |----------|----------|-------|---------------|--------------------|--------------------------------------|
# | complete | complete | 0.05  | None          | None               | 10, 20, None (the defaults)          |
# | crash    | failed   | None  | crash         | RuntimeError: boom | 10, None, None (died in Stage 2)     |
@pytest.mark.parametrize("built, written", [
    (make_outcome(), {"status": "complete", "value": 0.05, "failure_class": None, "error": None,
                      "timings": {"quantizer_seconds": 10, "recommender_seconds": 20, "test_seconds": None}}),
    (make_outcome("failed", None, "crash", "RuntimeError: boom", recommender_seconds=None),
     {"status": "failed", "value": None, "failure_class": "crash", "error": "RuntimeError: boom",
      "timings": {"quantizer_seconds": 10, "recommender_seconds": None, "test_seconds": None}}),
], ids=["complete", "crash"])
def test_an_outcome_has_the_runners_shape(built, written):
    assert built == written


def test_write_trial_writes_the_trial_json_the_runner_writes(tmp_path, monkeypatch):
    # the runner with its stages replaced: it completes with 0.45 after a 10 s quantizer and a 20 s recommender
    def stages_completing(spec, folder, trial, compile, timings):
        timings.update(quantizer_seconds=10, recommender_seconds=20)
        return 0.45
    monkeypatch.setattr(runner, "_run_stages", stages_completing)
    run_trial(make_spec(), tmp_path / "run", None, compile=True, context=CONTEXT)

    built = write_trial(tmp_path / "built", make_spec(), make_outcome(value=0.45))

    assert json.loads((built / "trial.json").read_text()) == json.loads((tmp_path / "run" / "trial.json").read_text())


def test_write_beat_writes_what_the_heartbeat_writes(tmp_path):
    path = tmp_path / "trial_0000" / "heartbeat"

    write_beat(path, T)

    assert (json.loads(path.read_text()), read_stamp(path)) == (
        {"host": socket.gethostname(), "pid": os.getpid(), "time": "2026-12-04T12:00:00+00:00"}, T)


def test_a_later_beat_replaces_the_earlier_one(tmp_path):
    # the heartbeat rewrites one file, so a second beat must replace the first, not fail as a create would
    path = tmp_path / "heartbeat"
    write_beat(path, T)

    write_beat(path, datetime(2026, 12, 4, 12, 1, 0, tzinfo=timezone.utc))

    assert read_stamp(path) == datetime(2026, 12, 4, 12, 1, 0, tzinfo=timezone.utc)


def test_optuna_logs_only_warnings_in_every_search_test():
    # set by the autouse fixture of the search conftest
    assert optuna.logging.get_verbosity() == optuna.logging.WARNING
