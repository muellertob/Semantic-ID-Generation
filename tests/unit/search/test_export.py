"""Tests for search/export.py on real journal files, trial folders and queue jobs in tmp_path."""
import dataclasses
import re
from datetime import datetime, timezone

import optuna
import pytest
from optuna.distributions import FloatDistribution, IntDistribution
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState, create_trial

from search.card import CardInfo, run_context
from search.export import rerun_table, trial_table
from search.json_files import create_json
from search.queue import claim_next, queue_reruns, release
from search.spec import TrialSpec

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
GPU = "NVIDIA GeForce RTX 3090"
# a trial.json context as the worker writes it; the export takes host, card, compile and git from it
CONTEXT = run_context(CardInfo(GPU, "GPU-1", (8, 6)), True, {"git_commit": "abc123", "git_status": []})
HOST = CONTEXT["host"]  # this machine's name
CARD = {"host": HOST, "gpu_name": GPU, "compile": True, "git_commit": "abc123", "git_clean": True}
SPEC_A = TrialSpec(dataset="toys", quantizer="rqvae", phase="A", quantizer_overrides={"train.lr": 0.01},
                   recommender_overrides={}, quantizer_seed=42, recommender_seed=42, semids_from=None,
                   max_steps=100_000, run_test=False, source={})


def _outcome(status, value=None, failure_class=None, error=None, test_seconds=None):
    return {"status": status, "value": value, "failure_class": failure_class, "error": error,
            "timings": {"quantizer_seconds": 600.0, "recommender_seconds": 3600.0, "test_seconds": test_seconds}}


def _outcome_columns(status, failure_class=None, error=None):
    return {"outcome_status": status, "failure_class": failure_class, "error": error, "quantizer_seconds": 600.0,
            "recommender_seconds": 3600.0, "test_seconds": None}


def _study(root, dataset="toys", name="A-rqvae"):
    folder = root / dataset / name
    folder.mkdir(parents=True)
    storage = JournalStorage(JournalFileBackend(str(folder / "journal.log")))
    return optuna.create_study(storage=storage, study_name=f"{dataset}/{name}", direction="maximize")


def _add(study, state, value=None, params=None, user_attrs=None):
    params = {"lr": 0.01} if params is None else params
    distributions = {name: IntDistribution(1, 8) if isinstance(param, int) else FloatDistribution(1e-4, 1.0, log=True)
                     for name, param in params.items()}
    study.add_trial(create_trial(state=state, value=value, params=params, distributions=distributions,
                                 user_attrs=user_attrs or {}))


def _folder(root, number, outcome, reaped=False, study="A-rqvae", context=CONTEXT):
    folder = root / "toys" / study / f"trial_{number:04d}"
    folder.mkdir(parents=True)
    data = {"spec": SPEC_A.to_json(), "context": context}
    if outcome is not None:
        data["outcome"] = outcome
    create_json(folder / "trial.json", data)
    if reaped:
        create_json(folder / "reaped", {"host": "gpu2", "pid": 1, "time": NOW.isoformat()})
    return folder


def _row(of, number, state, /, **columns):
    """A trial row of toys/A-rqvae with nothing from a folder; the times are the journal's own (study `of`)."""
    trial = of.trials[number]
    return {"dataset": "toys", "study": "A-rqvae", "phase": "A", "quantizer": "rqvae", "number": number,
            "state": state, "value": None, "datetime_start": trial.datetime_start,
            "datetime_complete": trial.datetime_complete, "params_lr": None,
            **dict.fromkeys(["outcome_status", "failure_class", "error", "quantizer_seconds",
                             "recommender_seconds", "test_seconds", "host", "gpu_name", "compile", "git_commit",
                             "git_clean"]),
            "reaped": False, **columns}


def _rows(table):
    # pandas marks a missing value as NaN or NaT; None makes rows comparable with ==
    return table.astype(object).where(table.notna(), None).to_dict("records")


def test_a_complete_trial_is_one_row_with_its_journal_and_folder_columns(tmp_path):
    study = _study(tmp_path)
    _add(study, TrialState.COMPLETE, 0.45)
    _folder(tmp_path, 0, _outcome("complete", 0.45))
    trial = study.trials[0]

    table = trial_table(tmp_path)

    assert (list(table.columns), _rows(table)) == (
        ["dataset", "study", "phase", "quantizer", "number", "state", "value", "datetime_start",
         "datetime_complete", "params_lr", "outcome_status", "failure_class", "error", "quantizer_seconds",
         "recommender_seconds", "test_seconds", "host", "gpu_name", "compile", "git_commit", "git_clean", "reaped"],
        [{"dataset": "toys", "study": "A-rqvae", "phase": "A", "quantizer": "rqvae", "number": 0,
          "state": "COMPLETE", "value": 0.45, "datetime_start": trial.datetime_start,
          "datetime_complete": trial.datetime_complete, "params_lr": 0.01, "outcome_status": "complete",
          "failure_class": None, "error": None, "quantizer_seconds": 600.0, "recommender_seconds": 3600.0,
          "test_seconds": None, "host": HOST, "gpu_name": GPU, "compile": True, "git_commit": "abc123",
          "git_clean": True, "reaped": False}])


def test_every_optuna_trial_gets_a_row_with_or_without_a_folder(tmp_path):
    # | trial | state    | folder                          | row                                 |
    # |-------|----------|---------------------------------|-------------------------------------|
    # | 0     | COMPLETE | trial.json with outcome         | value, outcome and card columns     |
    # | 1     | RUNNING  | trial.json, no outcome yet      | card columns, outcome empty         |
    # | 2     | WAITING  | none: no worker took it yet     | journal columns only, no params     |
    study = _study(tmp_path)
    _add(study, TrialState.COMPLETE, 0.45)
    _add(study, TrialState.RUNNING)
    _add(study, TrialState.WAITING, params={})
    _folder(tmp_path, 0, _outcome("complete", 0.45))
    _folder(tmp_path, 1, None)

    assert _rows(trial_table(tmp_path)) == [
        _row(study, 0, "COMPLETE", value=0.45, params_lr=0.01, **_outcome_columns("complete"), **CARD),
        _row(study, 1, "RUNNING", params_lr=0.01, **CARD),
        _row(study, 2, "WAITING")]


def test_a_retry_points_to_the_trial_it_repeats(tmp_path):
    # trial 0 was reaped (its worker died, no outcome); trial 1 ran the same parameters again
    study = _study(tmp_path)
    _add(study, TrialState.FAIL)
    _add(study, TrialState.COMPLETE, 0.45, user_attrs={"retry_of": 0})
    _folder(tmp_path, 0, None, reaped=True)
    _folder(tmp_path, 1, _outcome("complete", 0.45))

    assert _rows(trial_table(tmp_path)) == [
        _row(study, 0, "FAIL", params_lr=0.01, **CARD, reaped=True, user_attrs_retry_of=None),
        _row(study, 1, "COMPLETE", value=0.45, params_lr=0.01, **_outcome_columns("complete"), **CARD,
             user_attrs_retry_of=0)]


def test_a_trial_reaped_after_its_last_validation_shows_optunas_state_and_its_outcome(tmp_path):
    # Optuna's FAIL decides (no candidate, no value), but the folder shows the run did complete
    study = _study(tmp_path)
    _add(study, TrialState.FAIL)
    _folder(tmp_path, 0, _outcome("complete", 0.40), reaped=True)

    assert _rows(trial_table(tmp_path)) == [
        _row(study, 0, "FAIL", params_lr=0.01, **_outcome_columns("complete"), **CARD, reaped=True)]


def test_an_infeasible_trial_carries_its_failure_class(tmp_path):
    error = "CollisionOverflowError: Collision overflow"
    study = _study(tmp_path)
    _add(study, TrialState.FAIL, user_attrs={"failure": "infeasible"})
    _folder(tmp_path, 0, _outcome("failed", None, "infeasible", error))

    assert _rows(trial_table(tmp_path)) == [
        _row(study, 0, "FAIL", params_lr=0.01, **_outcome_columns("failed", "infeasible", error), **CARD,
             user_attrs_failure="infeasible")]


@pytest.mark.parametrize("outcome, written", [
    (_outcome("complete", 0.44), True),  # another value than the one Optuna was told
    (_outcome("failed", None, "crash", "RuntimeError: boom"), True),
    (None, False),  # no trial.json at all
])
def test_a_complete_trial_whose_folder_disagrees_with_optuna_is_refused(tmp_path, outcome, written):
    # the row would show the card and timings of another run next to Optuna's value
    _add(_study(tmp_path), TrialState.COMPLETE, 0.45)
    folder = _folder(tmp_path, 0, outcome) if written else tmp_path / "toys" / "A-rqvae" / "trial_0000"

    with pytest.raises(ValueError, match=re.escape(str(folder))):
        trial_table(tmp_path)


def test_a_trial_run_on_uncommitted_code_is_not_git_clean(tmp_path):
    study = _study(tmp_path)
    _add(study, TrialState.RUNNING)
    _folder(tmp_path, 0, None, context={**CONTEXT, "git_status": [" M search/export.py"]})

    assert _rows(trial_table(tmp_path)) == [_row(study, 0, "RUNNING", params_lr=0.01, **{**CARD, "git_clean": False})]


def test_studies_with_different_parameters_share_one_table(tmp_path):
    a = _study(tmp_path, name="A-rqvae")
    b = _study(tmp_path, name="B-rqvae")
    _add(a, TrialState.RUNNING, params={"lr": 0.01})
    _add(b, TrialState.RUNNING, params={"dropout": 0.2})

    table = trial_table(tmp_path)

    # a parameter column is empty in the rows of a study that does not search it
    assert (list(table.columns), _rows(table)) == (
        ["dataset", "study", "phase", "quantizer", "number", "state", "value", "datetime_start",
         "datetime_complete", "params_dropout", "params_lr", "outcome_status", "failure_class", "error",
         "quantizer_seconds", "recommender_seconds", "test_seconds", "host", "gpu_name", "compile", "git_commit",
         "git_clean", "reaped"],
        [_row(a, 0, "RUNNING", params_dropout=None, params_lr=0.01),
         _row(b, 0, "RUNNING", study="B-rqvae", phase="B", params_dropout=0.2, params_lr=None)])


def test_integer_parameters_and_user_attrs_stay_integers_next_to_empty_rows(tmp_path):
    # pandas would store 4 and 0 as 4.0 and 0.0 once a row lacks them; a retry_of of 0.0 names no trial folder
    study = _study(tmp_path)
    _add(study, TrialState.RUNNING, params={"layers": 4, "lr": 0.01})
    _add(study, TrialState.WAITING, params={}, user_attrs={"retry_of": 0})

    table = trial_table(tmp_path)[["params_layers", "params_lr", "user_attrs_retry_of"]]

    assert ({column: str(table[column].dtype) for column in table.columns}, _rows(table)) == (
        {"params_layers": "Int64", "params_lr": "float64", "user_attrs_retry_of": "Int64"},
        [{"params_layers": 4, "params_lr": 0.01, "user_attrs_retry_of": None},
         {"params_layers": None, "params_lr": None, "user_attrs_retry_of": 0}])


def test_queue_and_rerun_folders_are_no_studies(tmp_path):
    study = _study(tmp_path)
    _add(study, TrialState.RUNNING)
    (tmp_path / "toys" / "queue" / "final").mkdir(parents=True)
    (tmp_path / "toys" / "rerun" / "final").mkdir(parents=True)

    assert _rows(trial_table(tmp_path)) == [_row(study, 0, "RUNNING", params_lr=0.01)]


def test_trials_are_sorted_by_dataset_then_study(tmp_path):
    # created in reverse order: the order comes from the names, not from the creation
    toys_b = _study(tmp_path, "toys", "B-rqvae")
    toys_a = _study(tmp_path, "toys", "A-rqvae")
    onion = _study(tmp_path, "onion", "A-fsq")
    for study in (toys_b, toys_a, onion):
        _add(study, TrialState.RUNNING)

    assert _rows(trial_table(tmp_path)) == [
        _row(onion, 0, "RUNNING", dataset="onion", study="A-fsq", quantizer="fsq", params_lr=0.01),
        _row(toys_a, 0, "RUNNING", params_lr=0.01),
        _row(toys_b, 0, "RUNNING", study="B-rqvae", phase="B", params_lr=0.01)]


def test_a_journal_without_a_study_yet_has_no_rows(tmp_path):
    # study creation opens the journal file first and writes the study into it next
    (tmp_path / "toys" / "B-rqvae").mkdir(parents=True)
    (tmp_path / "toys" / "B-rqvae" / "journal.log").touch()
    study = _study(tmp_path)
    _add(study, TrialState.RUNNING)

    assert _rows(trial_table(tmp_path)) == [_row(study, 0, "RUNNING", params_lr=0.01)]


def test_a_journal_with_two_studies_is_refused(tmp_path):
    # a study folder holds one study: its trial folders could belong to either
    _study(tmp_path)
    storage = JournalStorage(JournalFileBackend(str(tmp_path / "toys" / "A-rqvae" / "journal.log")))
    optuna.create_study(storage=storage, study_name="toys/other")

    with pytest.raises(ValueError, match=re.escape(
            "holds the studies ['toys/A-rqvae', 'toys/other']; its folder holds toys/A-rqvae only")):
        trial_table(tmp_path)


def test_a_journal_of_another_folders_study_is_refused(tmp_path):
    # the journal of toys/A-rqvae copied to beauty: its rows would say beauty, and its trial folders are not there
    folder = tmp_path / "beauty" / "A-rqvae"
    folder.mkdir(parents=True)
    storage = JournalStorage(JournalFileBackend(str(folder / "journal.log")))
    optuna.create_study(storage=storage, study_name="toys/A-rqvae")

    with pytest.raises(ValueError, match=re.escape(
            "beauty/A-rqvae/journal.log holds the studies ['toys/A-rqvae']; its folder holds beauty/A-rqvae only")):
        trial_table(tmp_path)


@pytest.mark.parametrize("export", [trial_table, lambda root: rerun_table(root, NOW)], ids=["trials", "reruns"])
def test_a_missing_search_root_is_refused(tmp_path, export):
    # a mistyped root would otherwise give an empty table
    with pytest.raises(FileNotFoundError, match="no search root"):
        export(tmp_path / "typo")


# Reruns: source trials as search trials of toys (trial.json complete), jobs queued and claimed by the real queue.
def _rerun_row(**columns):
    """A rerun row of the final job A-rqvae trial 7, seed 7, with nothing from an attempt folder."""
    return {"dataset": "toys", "kind": "final", "source_study": "A-rqvae", "source_number": 7, "seed": 7,
            "require_gpu": GPU, "state": "queued", "attempts": 0, "value": None,
            **dict.fromkeys(["outcome_status", "failure_class", "error", "quantizer_seconds",
                             "recommender_seconds", "test_seconds", "host", "gpu_name", "compile", "git_commit",
                             "git_clean"]),
            **columns}


def _source(root, study, number, spec):
    folder = root / "toys" / study / f"trial_{number:04d}"
    folder.mkdir(parents=True)
    create_json(folder / "trial.json", {"spec": spec.to_json(), "context": CONTEXT,
                                        "outcome": _outcome("complete", 0.45)})
    return folder


def _attempt(root, outcome):
    claimed = claim_next(root / "toys", GPU, NOW)
    claimed.folder.mkdir(parents=True)
    data = {"spec": claimed.spec.to_json(), "context": CONTEXT}
    if outcome is not None:
        data["outcome"] = outcome
    create_json(claimed.folder / "trial.json", data)


@pytest.fixture
def final_job(tmp_path):
    return queue_reruns(_source(tmp_path, "A-rqvae", 7, SPEC_A), "final", [7], require_gpu=GPU)


def test_a_done_rerun_job_is_one_row_with_its_attempt_folder_columns(tmp_path, final_job):
    # a final run tests its checkpoint: its cost includes the test
    _attempt(tmp_path, _outcome("complete", 0.43, test_seconds=30.0))

    table = rerun_table(tmp_path, NOW)

    assert (list(table.columns), _rows(table)) == (
        ["dataset", "kind", "source_study", "source_number", "seed", "require_gpu", "state", "attempts", "value",
         "outcome_status", "failure_class", "error", "quantizer_seconds", "recommender_seconds", "test_seconds",
         "host", "gpu_name", "compile", "git_commit", "git_clean"],
        [{"dataset": "toys", "kind": "final", "source_study": "A-rqvae", "source_number": 7, "seed": 7,
          "require_gpu": GPU, "state": "done", "attempts": 1, "value": 0.43, "outcome_status": "complete",
          "failure_class": None, "error": None, "quantizer_seconds": 600.0, "recommender_seconds": 3600.0,
          "test_seconds": 30.0, "host": HOST, "gpu_name": GPU, "compile": True, "git_commit": "abc123",
          "git_clean": True}])


def _three_crashes(root):
    # each crash is released while retries are left; the third attempt ends the job
    for attempt in range(3):
        _attempt(root, _outcome("failed", None, "crash", f"RuntimeError: boom {attempt}"))
        release(root / "toys", NOW)


# | case    | files of the job                           | state   | attempts | outcome and card columns            |
# |---------|--------------------------------------------|---------|----------|-------------------------------------|
# | queued  | job only                                   | queued  | 0        | all empty: no attempt yet           |
# | running | claim-0, trial.json without outcome        | running | 1        | card filled, outcome empty          |
# | failed  | claims 0-2, releases 0-1, three crashes    | failed  | 3        | the last attempt's: "boom 2", crash |
@pytest.mark.parametrize("prepare, expected", [
    (lambda root: None, _rerun_row()),
    (lambda root: _attempt(root, None),  # just claimed, no outcome yet
     _rerun_row(state="running", attempts=1, **CARD)),
    (_three_crashes,  # the row shows the last attempt
     _rerun_row(state="failed", attempts=3, **_outcome_columns("failed", "crash", "RuntimeError: boom 2"), **CARD)),
])
def test_a_rerun_row_describes_the_jobs_last_attempt(tmp_path, final_job, prepare, expected):
    prepare(tmp_path)

    assert _rows(rerun_table(tmp_path, NOW)) == [expected]


def test_rerun_rows_are_sorted_by_seed_as_a_number(tmp_path):
    # the queue lists seed 10 first (queued first, and "s10" sorts before "s7" by name)
    queue_reruns(_source(tmp_path, "A-rqvae", 7, SPEC_A), "final", [10, 7], require_gpu=GPU)

    assert _rows(rerun_table(tmp_path, NOW)) == [_rerun_row(seed=7), _rerun_row(seed=10)]


def test_the_source_of_a_phase_b_confirm_is_the_b_trial_not_its_sids(tmp_path):
    a_trial = _source(tmp_path, "A-rqvae", 7, SPEC_A)
    (a_trial / "semids.pt").touch()  # the SIDs the B trial trained on
    spec_b = dataclasses.replace(SPEC_A, phase="B", quantizer_overrides={}, semids_from=str(a_trial))
    queue_reruns(_source(tmp_path, "B-rqvae", 3, spec_b), "confirm", [7])

    assert _rows(rerun_table(tmp_path, NOW)) == [
        _rerun_row(kind="confirm", source_study="B-rqvae", source_number=3, require_gpu=None)]


def test_an_empty_search_root_gives_two_empty_tables_with_their_columns(tmp_path):
    # the tables are read before the first trial, too
    trials, reruns = trial_table(tmp_path), rerun_table(tmp_path, NOW)

    assert (list(trials.columns), len(trials), list(reruns.columns), len(reruns)) == (
        ["dataset", "study", "phase", "quantizer", "number", "state", "value", "datetime_start",
         "datetime_complete", "outcome_status", "failure_class", "error", "quantizer_seconds",
         "recommender_seconds", "test_seconds", "host", "gpu_name", "compile", "git_commit", "git_clean", "reaped"], 0,
        ["dataset", "kind", "source_study", "source_number", "seed", "require_gpu", "state", "attempts", "value",
         "outcome_status", "failure_class", "error", "quantizer_seconds", "recommender_seconds", "test_seconds",
         "host", "gpu_name", "compile", "git_commit", "git_clean"], 0)
