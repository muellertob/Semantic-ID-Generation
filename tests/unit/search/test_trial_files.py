"""Tests for search/trial_files.py."""
import dataclasses

import pytest

from search.json_files import create_json
from search.spec import TrialSpec
from search.trial_files import sid_source

# the Phase A trial whose SIDs a toys / rqvae Phase B run trains on
SOURCE = TrialSpec(dataset="toys", quantizer="rqvae", phase="A", quantizer_overrides={"train.lr": 3e-4},
                   recommender_overrides={}, quantizer_seed=42, recommender_seed=42, semids_from=None,
                   max_steps=200_000, run_test=False,
                   source={"study": "toys/A-rqvae", "trial_number": 3, "retry_of": None})
COMPLETE = {"status": "complete", "value": 0.05, "failure_class": None, "error": None,
            "timings": {"quantizer_seconds": 10, "recommender_seconds": 20, "test_seconds": None}}
CRASHED = {"status": "failed", "value": None, "failure_class": "crash", "error": "RuntimeError: boom",
           "timings": {"quantizer_seconds": 10, "recommender_seconds": None, "test_seconds": None}}


def _trial(folder, spec=SOURCE, outcome=COMPLETE, semids=True):
    # a trial folder as the runner leaves it: the head (spec, context) first, the outcome at the end
    folder.mkdir(parents=True)
    trial = {"spec": spec.to_json(), "context": {}}
    if outcome is not None:
        trial["outcome"] = outcome
    create_json(folder / "trial.json", trial)
    if semids:
        (folder / "semids.pt").touch()
    return folder


def test_a_complete_phase_a_trial_of_the_cell_with_its_sids_is_a_sid_source(tmp_path):
    # its spec is returned: a final run of a Phase B trial takes over its quantizer config
    assert sid_source(_trial(tmp_path / "trial_0003"), "toys", "rqvae") == SOURCE


# source trial (for toys / rqvae)          | why refused
# Phase A of rqkmeans                      | another quantizer's SIDs, trained on without an error
# Phase A of beauty                        | another dataset's SIDs
# confirm rerun of the rqvae trial         | SIDs of a rerun seed, not of the trial; its finals fail later
# Phase B trial                            | a recommender trial: its SIDs are another trial's
# Phase A trial that took another's SIDs   | the same, inside Phase A
@pytest.mark.parametrize("changes", [
    {"quantizer": "rqkmeans"},
    {"dataset": "beauty"},
    {"phase": "confirm"},
    {"phase": "B", "semids_from": "/search/toys/A-rqvae/trial_0001", "quantizer_overrides": {}},
    {"semids_from": "/search/toys/A-rqvae/trial_0001", "quantizer_overrides": {}},
])
def test_only_a_phase_a_trial_of_the_same_dataset_and_quantizer_is_a_sid_source(tmp_path, changes):
    source = _trial(tmp_path / "trial_0003", dataclasses.replace(SOURCE, **changes))

    with pytest.raises(ValueError, match="is no Phase A trial of toys / rqvae$"):
        sid_source(source, "toys", "rqvae")


# a trial that has not completed may have written no SIDs, or SIDs of a broken quantizer
@pytest.mark.parametrize("outcome, shown", [(None, "not written"), (CRASHED, "failed")])
def test_only_a_complete_trial_is_a_sid_source(tmp_path, outcome, shown):
    source = _trial(tmp_path / "trial_0003", outcome=outcome)

    with pytest.raises(ValueError, match=f"is no complete trial: its outcome is {shown}$"):
        sid_source(source, "toys", "rqvae")


def test_a_folder_without_trial_json_is_no_sid_source(tmp_path):
    # named as the SID source, so a refused rerun of a Phase B trial says which of its two folders is wrong
    with pytest.raises(ValueError, match=r"^semids_from \S+ is no trial folder: it holds no trial.json$"):
        sid_source(tmp_path / "trial_0003", "toys", "rqvae")


def test_a_trial_without_its_sids_is_no_sid_source(tmp_path):
    # every run on it would fail loading them, each only after its retries
    source = _trial(tmp_path / "trial_0003", semids=False)

    with pytest.raises(ValueError, match="holds no semids.pt"):
        sid_source(source, "toys", "rqvae")
