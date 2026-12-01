"""Tests for search/queue.py on trial folders and job files in tmp_path, laid out as the worker writes them."""
import dataclasses
import json
import os
import socket
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest

from search import queue
from search.json_files import create_json
from search.layout import rerun_folder
from search.queue import (Claimed, JobStatus, claim_next, confirm_spec, final_spec, job_status, queue_reruns,
                          read_job, release)
from search.spec import TrialSpec

# Two search trials of one cell (Toys, RQ-VAE):
# | trial                 | phase | quantizer overrides Q | recommender overrides | seeds | semids_from    |
# |-----------------------|-------|-----------------------|-----------------------|-------|----------------|
# | A-rqvae/trial_0007    | A     | {lr: 3e-4, beta: 0.25}| {}                    | 42/42 | None (fits it) |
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
    folder = _trial(tmp_path / "toys" / "A-rqvae" / "trial_0007", SPEC_A)
    (folder / "semids.pt").touch()  # the SIDs it fitted, which the B trial trains on
    return folder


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


@pytest.mark.parametrize("kind", ["confirm", "final"])
def test_a_phase_b_rerun_refuses_a_sid_source_without_its_sids(tmp_path, a_trial, b_trial, kind):
    # the same check as at init: a confirm would train on missing SIDs, failing only after its retries
    (a_trial / "semids.pt").unlink()

    with pytest.raises(ValueError, match="holds no semids.pt"):
        queue_reruns(b_trial, kind, [7])
    assert _queued(tmp_path) == []


def test_a_rerun_from_a_folder_without_trial_json_is_refused_by_name(tmp_path):
    # the same message as init gives, instead of a bare FileNotFoundError
    folder = tmp_path / "toys" / "A-rqvae" / "trial_0007"
    folder.mkdir(parents=True)

    with pytest.raises(ValueError, match="is no trial folder: it holds no trial.json"):
        queue_reruns(folder, "confirm", [7])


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


def test_a_job_removed_by_hand_is_not_queued_again_while_its_attempts_remain(tmp_path, a_trial):
    # its old claim would make the new job look taken (or done) forever, so it would never run
    [job] = queue_reruns(a_trial, "confirm", [7])
    job.with_suffix(".claim-0").write_text("{}")
    job.unlink()

    with pytest.raises(ValueError, match="was deleted after a worker took it"):
        queue_reruns(a_trial, "confirm", [7], run_test=True)

    assert _queued(tmp_path) == ["toys/queue/confirm/A-rqvae-t0007-s7.claim-0"]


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


def test_a_job_is_read_back_as_the_spec_and_card_it_was_queued_with(a_trial):
    [job] = queue_reruns(a_trial, "confirm", [7], require_gpu=GPU)

    assert read_job(job) == (_confirm_a(a_trial, 7), GPU)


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


# ---- taking and releasing jobs ------------------------------------------------------------------------------------
# Three jobs in <tmp>/toys/queue; X is older than Y although its name sorts after Y's:
# | job                             | kind    | mtime | runs in (first attempt)                 |
# |---------------------------------|---------|-------|-----------------------------------------|
# | X  confirm/A-rqvae-t0007-s99    | confirm | 100   | rerun/confirm/A-rqvae-t0007/seed_99     |
# | Y  confirm/A-rqvae-t0007-s7     | confirm | 200   | rerun/confirm/A-rqvae-t0007/seed_7      |
# | F  final/B-rqvae-t0012-s1       | final   | 300   | rerun/final/B-rqvae-t0012/seed_1        |
# Every job file carries the same spec, RERUN: these tests are about which job is taken, not what it trains.
# Claims, releases and heartbeats are written minutes before NOW; GRACE is 15 min, MAX_RETRIES 2.
NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
RERUN = dataclasses.replace(SPEC_A, phase="confirm", quantizer_seed=99, recommender_seed=99,
                            source={"from": "/search/toys/A-rqvae/trial_0007"})
GPU_2080 = "NVIDIA GeForce RTX 2080 Ti"
CRASH = {**COMPLETE, "status": "failed", "value": None, "failure_class": "crash", "error": "RuntimeError: CUDA error"}
INFEASIBLE = {**COMPLETE, "status": "failed", "value": None, "failure_class": "infeasible",
              "error": "CollisionOverflowError: too many collisions"}


def _job(dataset, kind, name, mtime, require_gpu=None):
    path = dataset / "queue" / kind / name
    path.parent.mkdir(parents=True, exist_ok=True)
    create_json(path, {"spec": RERUN.to_json(), "require_gpu": require_gpu})
    os.utime(path, (mtime, mtime))
    return path


@pytest.fixture
def dataset(tmp_path):
    return tmp_path / "toys"


@pytest.fixture
def x(dataset):
    return _job(dataset, "confirm", "A-rqvae-t0007-s99.json", 100)


@pytest.fixture
def y(dataset):
    return _job(dataset, "confirm", "A-rqvae-t0007-s7.json", 200)


def _stamp(path, minutes_ago, host="gpu1"):
    path.parent.mkdir(parents=True, exist_ok=True)
    time = (NOW - timedelta(minutes=minutes_ago)).isoformat(timespec="seconds")
    path.write_text(json.dumps({"host": host, "pid": 1, "time": time}))


def _taken(job, attempt=0, minutes_ago=60, released=False):
    _stamp(job.with_suffix(f".claim-{attempt}"), minutes_ago)
    if released:
        _stamp(job.with_suffix(f".release-{attempt}"), minutes_ago)


def _rerun_trial(outcome):
    return {"spec": RERUN.to_json(), "context": {}, "outcome": outcome}


def _ended(job, attempt, outcome, beat_minutes_ago=600):
    """The run folder as the runner leaves it: trial.json with the outcome, a heartbeat that stopped at the end."""
    folder = rerun_folder(job, attempt)
    folder.mkdir(parents=True)
    create_json(folder / "trial.json", _rerun_trial(outcome))
    _stamp(folder / "heartbeat", beat_minutes_ago)


def _beat(job, attempt, minutes_ago):
    _stamp(rerun_folder(job, attempt) / "heartbeat", minutes_ago)


def _side_files(job):
    return sorted(path.name for path in job.parent.glob(f"{job.stem}.*") if path != job)


def test_the_oldest_queued_job_is_claimed(dataset, x, y):
    claimed = claim_next(dataset, GPU_2080, NOW)

    assert (claimed, json.loads(x.with_suffix(".claim-0").read_text())) == (
        Claimed(x, 0, RERUN, dataset / "rerun/confirm/A-rqvae-t0007/seed_99"),
        {"host": socket.gethostname(), "pid": os.getpid(), "time": "2026-11-30T12:00:00+00:00"})


def test_final_jobs_are_claimed_before_confirm_jobs(dataset, x, y):
    # F is the newest job, but finals come first
    f = _job(dataset, "final", "B-rqvae-t0012-s1.json", 300)

    assert claim_next(dataset, GPU_2080, NOW) == Claimed(f, 0, RERUN, dataset / "rerun/final/B-rqvae-t0012/seed_1")


def test_a_claimed_job_is_skipped(dataset, x, y):
    _taken(x, minutes_ago=1)

    assert claim_next(dataset, GPU_2080, NOW) == Claimed(y, 0, RERUN, dataset / "rerun/confirm/A-rqvae-t0007/seed_7")


def test_a_worker_that_loses_the_race_for_a_job_takes_the_next_one(dataset, x, y, monkeypatch):
    # another worker creates X's claim between this worker's look at the queue and its own create
    real_create_json = queue.create_json

    def other_worker_first(path, data):
        if path == x.with_suffix(".claim-0"):
            _stamp(path, 0, host="gpu2")
        real_create_json(path, data)
    monkeypatch.setattr(queue, "create_json", Mock(side_effect=other_worker_first))

    claimed = claim_next(dataset, GPU_2080, NOW)

    assert (claimed, json.loads(x.with_suffix(".claim-0").read_text())) == (
        Claimed(y, 0, RERUN, dataset / "rerun/confirm/A-rqvae-t0007/seed_7"),
        {"host": "gpu2", "pid": 1, "time": "2026-11-30T12:00:00+00:00"})


@pytest.mark.parametrize("gpu_name, job, folder", [
    (GPU_2080, "queue/confirm/A-rqvae-t0007-s99.json", "rerun/confirm/A-rqvae-t0007/seed_99"),
    (GPU, "queue/final/B-rqvae-t0012-s1.json", "rerun/final/B-rqvae-t0012/seed_1"),
    (None, "queue/confirm/A-rqvae-t0007-s99.json", "rerun/confirm/A-rqvae-t0007/seed_99"),
], ids=["other-card", "required-card", "no-gpu"])
def test_a_job_that_requires_a_card_is_taken_only_by_that_card(dataset, x, y, gpu_name, job, folder):
    # other workers skip F and take X, the oldest job they may run
    _job(dataset, "final", "B-rqvae-t0012-s1.json", 300, require_gpu=GPU)

    assert claim_next(dataset, gpu_name, NOW) == Claimed(dataset / job, 0, RERUN, dataset / folder)


@pytest.mark.parametrize("taken", [False, True], ids=["empty-queue", "all-taken"])
def test_with_nothing_to_take_no_job_is_claimed(dataset, taken):
    if taken:
        _taken(_job(dataset, "confirm", "A-rqvae-t0007-s99.json", 100), minutes_ago=1)

    assert claim_next(dataset, GPU_2080, NOW) is None


def test_a_crashed_attempt_is_released_and_retried_in_a_folder_of_its_own(dataset, x):
    # a crash may be the host's fault, not the config's; the failed attempt's folder stays as it is
    _taken(x)
    _ended(x, 0, CRASH)

    assert (release(dataset, NOW), claim_next(dataset, GPU_2080, NOW)) == (
        [x.with_suffix(".release-0")],
        Claimed(x, 1, RERUN, dataset / "rerun/confirm/A-rqvae-t0007/seed_99-retry1"))


# | case                      | heartbeat age | claim age | released | why                                      |
# |---------------------------|---------------|-----------|----------|------------------------------------------|
# | dead worker               | 16 min        | 60 min    | yes      | older than the grace                     |
# | at the grace              | 15 min        | 60 min    | no       | "older than", as for trials              |
# | live worker               | 14 min        | 60 min    | no       | the heartbeat counts, not the old claim  |
# | died before its first beat| -             | 16 min    | yes      | the claim time stands in for the beat    |
# | just taken                | -             | 1 min     | no       | the run has not started its heartbeat yet|
@pytest.mark.parametrize("beat, claim, released", [(16, 60, True), (15, 60, False), (14, 60, False),
                                                   (None, 16, True), (None, 1, False)],
                         ids=["dead", "at-grace", "live", "died-before-beat", "just-taken"])
def test_an_attempt_is_released_only_when_its_last_sign_of_life_is_older_than_the_grace(dataset, x, beat, claim, released):
    _taken(x, minutes_ago=claim)
    if beat is not None:
        _beat(x, 0, beat)

    assert release(dataset, NOW) == ([x.with_suffix(".release-0")] if released else [])


@pytest.mark.parametrize("outcome", [COMPLETE, INFEASIBLE], ids=["complete", "infeasible"])
def test_a_complete_or_infeasible_attempt_is_never_released(dataset, x, outcome):
    # a complete run is done; an infeasible config fails again on every seed
    _taken(x)
    _ended(x, 0, outcome)

    assert (release(dataset, NOW), claim_next(dataset, GPU_2080, NOW)) == ([], None)


def test_after_two_retries_a_crashed_job_is_failed_for_good(dataset, x):
    _taken(x, 0, released=True)
    _taken(x, 1, released=True)
    _taken(x, 2)
    _ended(x, 2, CRASH)

    assert (release(dataset, NOW), job_status(x, NOW)) == ([], JobStatus("failed", 3, _rerun_trial(CRASH)))


def test_releasing_again_adds_nothing(dataset, x):
    _taken(x)
    _ended(x, 0, CRASH)

    assert (release(dataset, NOW), release(dataset, NOW)) == ([x.with_suffix(".release-0")], [])


def test_a_releaser_that_loses_the_race_creates_nothing(dataset, x, monkeypatch):
    # another releaser creates the release between this one's look at the job and its own create
    _taken(x)
    _ended(x, 0, CRASH)
    real_create_json = queue.create_json

    def other_releaser_first(path, data):
        if path == x.with_suffix(".release-0"):
            _stamp(path, 0, host="gpu2")
        real_create_json(path, data)
    monkeypatch.setattr(queue, "create_json", Mock(side_effect=other_releaser_first))

    assert (release(dataset, NOW), json.loads(x.with_suffix(".release-0").read_text())) == (
        [], {"host": "gpu2", "pid": 1, "time": "2026-11-30T12:00:00+00:00"})


def test_a_released_attempt_leaves_the_next_attempt_alone(dataset, x):
    # attempt 0 crashed and was released; attempt 1 was just taken and has no heartbeat yet
    _taken(x, 0, released=True)
    _ended(x, 0, CRASH)
    _taken(x, 1, minutes_ago=1)
    claim_1 = x.with_suffix(".claim-1").read_text()

    assert (release(dataset, NOW), _side_files(x), x.with_suffix(".claim-1").read_text()) == (
        [], ["A-rqvae-t0007-s99.claim-0", "A-rqvae-t0007-s99.claim-1", "A-rqvae-t0007-s99.release-0"], claim_1)


# trial: the last attempt's trial.json, named by its outcome; None while that attempt has written none
# | case        | files of X                         | state, attempts, trial | why                                   |
# |-------------|------------------------------------|------------------------|---------------------------------------|
# | new         | job only                           | queued, 0, None        | nothing taken yet                     |
# | live        | claim-0, heartbeat 1 min           | running, 1, None       | its worker shows life                 |
# | dead-worker | claim-0, heartbeat 16 min          | stale, 1, None         | older than the grace, retries left    |
# | crashed     | claim-0, outcome crash             | stale, 1, crash        | a crash is retried like a dead worker |
# | complete    | claim-0, outcome complete          | done, 1, complete      | a complete outcome ends the job       |
# | infeasible  | claim-0, outcome infeasible        | failed, 1, infeasible  | never retried                         |
# | released    | claim-0, release-0, outcome crash  | queued, 1, crash       | attempt 1 can be taken                |
# | retried     | claim 0-2, release 0-1, beat 1 min | running, 3, None       | released attempts count too           |
@pytest.mark.parametrize("prepare, expected", [
    (lambda x: None, JobStatus("queued", 0, None)),
    (lambda x: (_taken(x), _beat(x, 0, 1)), JobStatus("running", 1, None)),
    (lambda x: (_taken(x), _beat(x, 0, 16)), JobStatus("stale", 1, None)),
    (lambda x: (_taken(x), _ended(x, 0, CRASH)), JobStatus("stale", 1, _rerun_trial(CRASH))),
    (lambda x: (_taken(x), _ended(x, 0, COMPLETE)), JobStatus("done", 1, _rerun_trial(COMPLETE))),
    (lambda x: (_taken(x), _ended(x, 0, INFEASIBLE)), JobStatus("failed", 1, _rerun_trial(INFEASIBLE))),
    (lambda x: (_taken(x, 0, released=True), _ended(x, 0, CRASH)), JobStatus("queued", 1, _rerun_trial(CRASH))),
    (lambda x: (_taken(x, 0, released=True), _taken(x, 1, released=True), _taken(x, 2), _beat(x, 2, 1)),
     JobStatus("running", 3, None)),
], ids=["new", "live", "dead-worker", "crashed", "complete", "infeasible", "released", "retried"])
def test_a_job_counts_every_attempt_and_has_the_state_and_trial_of_its_last_one(x, prepare, expected):
    prepare(x)

    assert job_status(x, NOW) == expected


@pytest.mark.parametrize("call", [lambda dataset, now: claim_next(dataset, GPU, now), release,
                                  lambda dataset, now: job_status(dataset / "queue/confirm/A-rqvae-t0007-s99.json",
                                                                  now)],
                         ids=["claim_next", "release", "job_status"])
def test_a_naive_time_is_refused(dataset, x, call):
    # a naive time stamped into a claim would make every later comparison with UTC times fail
    with pytest.raises(ValueError, match="now must be timezone-aware"):
        call(dataset, datetime(2026, 11, 30, 12, 0))
