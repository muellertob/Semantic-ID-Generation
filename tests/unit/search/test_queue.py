"""Tests for search/queue.py on trial folders in tmp_path, laid out as the worker writes them."""
import dataclasses
import json
from unittest.mock import Mock

import pytest

from search import queue
from search.json_files import create_json
from search.queue import confirm_spec, final_spec, queue_reruns
from search.spec import TrialSpec

# Two search trials of one cell (Toys, RQ-VAE):
# | trial                 | phase | quantizer overrides Q | recommender overrides | seeds | semids_from    |
# |-----------------------|-------|-----------------------|-----------------------|-------|----------------|
# | A-rqvae/trial_0007    | A     | {lr: 3e-4, beta: 0.25}| {}                    | 42/42 | None           |
# | B-rqvae/trial_0012    | B     | {}                    | R {lr: 1e-3, wd: 1e-4}| 42/42 | the A trial    |
Q = {"train.lr": 3e-4, "train.beta": 0.25}
R = {"training.learning_rate": 1e-3, "training.weight_decay": 1e-4}
SPEC_A = TrialSpec(dataset="toys", quantizer="rqvae", phase="A", quantizer_overrides=Q, recommender_overrides={},
                   quantizer_seed=42, recommender_seed=42, semids_from=None, max_steps=200_000, run_test=False,
                   source={"study": "A-rqvae", "trial_number": 7, "retry_of": None})
COMPLETE = {"status": "complete", "value": 0.05, "failure_class": None, "error": None,
            "timings": {"quantizer_seconds": 10, "recommender_seconds": 20, "test_seconds": None}}
GPU = "NVIDIA GeForce RTX 3090"


def _trial(folder, spec, outcome=COMPLETE):
    folder.mkdir(parents=True)
    data = {"spec": spec.to_json(), "context": {"host": "gpu1"}}
    if outcome is not None:
        data["outcome"] = outcome
    create_json(folder / "trial.json", data)
    return folder


@pytest.fixture
def a_trial(tmp_path):
    return _trial(tmp_path / "toys" / "A-rqvae" / "trial_0007", SPEC_A)


@pytest.fixture
def b_trial(tmp_path, a_trial):
    spec = dataclasses.replace(SPEC_A, phase="B", quantizer_overrides={}, recommender_overrides=R,
                               semids_from=str(a_trial), source={"study": "B-rqvae", "trial_number": 12})
    return _trial(tmp_path / "toys" / "B-rqvae" / "trial_0012", spec)


def _confirm_a(a_trial, seed):
    """The expected confirm spec of the A trial (row "confirm of a Phase A trial")."""
    return dataclasses.replace(SPEC_A, phase="confirm", quantizer_seed=seed, recommender_seed=seed,
                               source={"from": str(a_trial)})


def _queued(tmp_path):
    return sorted(str(path.relative_to(tmp_path)) for path in tmp_path.glob("toys/queue/*/*"))


def test_a_confirm_of_a_phase_a_trial_reruns_the_whole_pipeline_with_the_new_seed(a_trial):
    # Phase A ranks quantizer configs, so the quantizer is fitted again with the new seed
    assert confirm_spec(a_trial, 7, False) == dataclasses.replace(
        SPEC_A, phase="confirm", quantizer_seed=7, recommender_seed=7, source={"from": str(a_trial)})


def test_a_confirm_of_a_phase_b_trial_reruns_only_the_recommender_on_the_same_sids(a_trial, b_trial):
    # the quantizer seed stays 42: the SIDs at semids_from came from that seed
    assert confirm_spec(b_trial, 7, False) == TrialSpec(
        dataset="toys", quantizer="rqvae", phase="confirm", quantizer_overrides={}, recommender_overrides=R,
        quantizer_seed=42, recommender_seed=7, semids_from=str(a_trial), max_steps=200_000, run_test=False,
        source={"from": str(b_trial)})


def test_a_confirm_runs_the_test_set_when_asked(a_trial):
    assert confirm_spec(a_trial, 7, True) == dataclasses.replace(
        SPEC_A, phase="confirm", quantizer_seed=7, recommender_seed=7, run_test=True, source={"from": str(a_trial)})


def test_a_final_of_a_phase_a_trial_reruns_the_whole_pipeline_with_the_test_set(a_trial):
    assert final_spec(a_trial, 1) == dataclasses.replace(
        SPEC_A, phase="final", quantizer_seed=1, recommender_seed=1, run_test=True, source={"from": str(a_trial)})


def test_a_final_of_a_phase_b_trial_fits_the_quantizer_config_of_its_phase_a_trial(a_trial, b_trial):
    # the candidate is A's quantizer with B's recommender; each final seed fits its own SIDs
    assert final_spec(b_trial, 1) == TrialSpec(
        dataset="toys", quantizer="rqvae", phase="final", quantizer_overrides=Q, recommender_overrides=R,
        quantizer_seed=1, recommender_seed=1, semids_from=None, max_steps=200_000, run_test=True,
        source={"from": str(b_trial), "quantizer_from": str(a_trial)})


@pytest.mark.parametrize("change", [
    {"phase": "B", "quantizer_overrides": {}, "semids_from": "/search/toys/A-rqvae/trial_0001"},
    {"dataset": "music4all_onion"},
    {"quantizer": "fsq"},
], ids=["phase-b-trial", "other-dataset", "other-quantizer"])
def test_a_phase_b_final_refuses_sids_that_are_not_from_a_phase_a_trial_of_its_cell(tmp_path, change):
    other = _trial(tmp_path / "toys" / "A-other" / "trial_0003", dataclasses.replace(SPEC_A, **change))
    b_spec = dataclasses.replace(SPEC_A, phase="B", quantizer_overrides={}, recommender_overrides=R,
                                 semids_from=str(other))
    b_trial = _trial(tmp_path / "toys" / "B-rqvae" / "trial_0012", b_spec)

    with pytest.raises(ValueError, match=rf"{other} is no Phase A trial of toys / rqvae"):
        final_spec(b_trial, 1)


@pytest.mark.parametrize("outcome, shown", [
    ({**COMPLETE, "status": "failed", "value": None, "failure_class": "crash", "error": "RuntimeError: boom"},
     "failed"),
    ({**COMPLETE, "status": "failed", "value": None, "failure_class": "infeasible",
      "error": "CollisionOverflowError: too many collisions"}, "failed"),
    (None, "not written yet"),
], ids=["crash", "infeasible", "running"])
def test_only_a_complete_trial_is_a_candidate(tmp_path, outcome, shown):
    folder = _trial(tmp_path / "toys" / "A-rqvae" / "trial_0007", SPEC_A, outcome)

    with pytest.raises(ValueError, match=f"its outcome is {shown}"):
        confirm_spec(folder, 7, False)


@pytest.mark.parametrize("phase", ["confirm", "final"])
def test_a_rerun_is_not_rerun_again(tmp_path, phase):
    folder = _trial(tmp_path / "toys" / "rerun" / "trial_0007", dataclasses.replace(SPEC_A, phase=phase))

    with pytest.raises(ValueError, match=f"is a {phase} run"):
        final_spec(folder, 1)


def test_one_job_is_written_per_seed(tmp_path, a_trial):
    created = queue_reruns(a_trial, "confirm", [7, 99])

    assert (created, [json.loads(path.read_text()) for path in created]) == (
        [tmp_path / "toys/queue/confirm/A-rqvae-t0007-s7.json", tmp_path / "toys/queue/confirm/A-rqvae-t0007-s99.json"],
        [{"spec": _confirm_a(a_trial, 7).to_json(), "require_gpu": None},
         {"spec": _confirm_a(a_trial, 99).to_json(), "require_gpu": None}])


def test_queuing_the_same_reruns_twice_adds_nothing(tmp_path, a_trial):
    queue_reruns(a_trial, "confirm", [7, 99])
    before = {path: path.read_text() for path in (tmp_path / "toys/queue/confirm").iterdir()}

    assert (queue_reruns(a_trial, "confirm", [7, 99]),
            {path: path.read_text() for path in (tmp_path / "toys/queue/confirm").iterdir()}) == ([], before)


def test_a_queued_job_with_other_content_is_refused_before_anything_is_written(tmp_path, a_trial):
    # seed 7 is queued without the test set; asking again with it must not keep the old job silently,
    # and seed 99 must not be queued half-way
    queue_reruns(a_trial, "confirm", [7])
    job = tmp_path / "toys/queue/confirm/A-rqvae-t0007-s7.json"
    before = job.read_text()

    with pytest.raises(ValueError, match=f"{job} exists with other content"):
        queue_reruns(a_trial, "confirm", [7, 99], run_test=True)

    assert (_queued(tmp_path), job.read_text()) == (["toys/queue/confirm/A-rqvae-t0007-s7.json"], before)


def test_a_job_queued_by_another_caller_meanwhile_with_other_content_is_refused(tmp_path, a_trial, monkeypatch):
    # two hosts queue the same rerun at once, one with the test set: the loser must not drop its request silently
    other = {"spec": _confirm_a(a_trial, 7).to_json(), "require_gpu": GPU}

    def created_meanwhile(path, data):
        path.write_text(json.dumps(other))
        raise FileExistsError(path)
    monkeypatch.setattr(queue, "create_json", Mock(side_effect=created_meanwhile))

    with pytest.raises(ValueError, match="exists with other content"):
        queue_reruns(a_trial, "confirm", [7])


def test_a_relative_source_is_queued_under_its_study_with_an_absolute_origin(tmp_path, a_trial, monkeypatch):
    # rerun --from is typed by hand, often relative; workers on other hosts read "from" in other folders
    monkeypatch.chdir(a_trial.parent)

    [job] = queue_reruns("trial_0007", "confirm", [7])

    assert (job, json.loads(job.read_text())) == (tmp_path / "toys/queue/confirm/A-rqvae-t0007-s7.json",
                                                  {"spec": _confirm_a(a_trial, 7).to_json(), "require_gpu": None})


def test_a_final_job_records_the_required_gpu(tmp_path, a_trial, b_trial):
    [job] = queue_reruns(b_trial, "final", [1], require_gpu=GPU)

    # the spec is row "final of a Phase B trial"; the job adds only where it may run
    final = TrialSpec(dataset="toys", quantizer="rqvae", phase="final", quantizer_overrides=Q, recommender_overrides=R,
                      quantizer_seed=1, recommender_seed=1, semids_from=None, max_steps=200_000, run_test=True,
                      source={"from": str(b_trial), "quantizer_from": str(a_trial)})

    assert (job, json.loads(job.read_text())) == (tmp_path / "toys/queue/final/B-rqvae-t0012-s1.json",
                                                  {"spec": final.to_json(), "require_gpu": GPU})


def test_an_unknown_kind_is_refused(tmp_path, a_trial):
    # a typo would otherwise create a queue folder no worker reads
    with pytest.raises(ValueError, match="kind must be one of"):
        queue_reruns(a_trial, "retest", [7])

    assert _queued(tmp_path) == []


def test_an_empty_seed_list_is_refused(tmp_path, a_trial):
    # an empty list would succeed while queuing nothing
    with pytest.raises(ValueError, match="no seeds"):
        queue_reruns(a_trial, "confirm", [])

    assert _queued(tmp_path) == []
