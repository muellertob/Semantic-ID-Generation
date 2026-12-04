"""Tests for search/study.py."""
import dataclasses
import json
from datetime import datetime, timedelta, timezone
from unittest import mock

import optuna
import pytest
from optuna.pruners import NopPruner
from optuna.study import StudyDirection
from optuna.trial import TrialState, create_trial

from search.json_files import create_json
from search.layout import trial_folder
from search.spec import TrialSpec
from search.study import init_study, load_study, make_sampler, open_storage, slots_left, uses_slot

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
# Phase A of RQ-KMeans: 2 × 2 = 4 points, enqueued in this order
GRID = {"input": ["l2", "center_l2"], "L": [2, 3]}
GRID_POINTS = [{"input": "l2", "L": 2}, {"input": "l2", "L": 3},
               {"input": "center_l2", "L": 2}, {"input": "center_l2", "L": 3}]
# the Phase A trial whose SIDs a toys / rqvae Phase B study trains on
SOURCE = TrialSpec(dataset="toys", quantizer="rqvae", phase="A", quantizer_overrides={"train.lr": 3e-4},
                   recommender_overrides={}, quantizer_seed=42, recommender_seed=42, semids_from=None,
                   max_steps=200_000, run_test=False,
                   source={"study": "toys/A-rqvae", "trial_number": 3, "retry_of": None})


@pytest.fixture(autouse=True)
def quiet_optuna():
    optuna.logging.set_verbosity(optuna.logging.WARNING)


def _sid_source(folder, spec=SOURCE, semids=True):
    # a complete trial folder as the runner leaves it: the head (spec, context), then the outcome
    folder.mkdir(parents=True)
    outcome = {"status": "complete", "value": 0.05, "failure_class": None, "error": None,
               "timings": {"quantizer_seconds": 10, "recommender_seconds": 20, "test_seconds": None}}
    create_json(folder / "trial.json", {"spec": spec.to_json(), "context": {}, "outcome": outcome})
    if semids:
        folder.joinpath("semids.pt").touch()
    return folder


def _waiting(study):
    # an enqueued trial holds its parameters in fixed_params until a worker takes it
    return [trial.system_attrs["fixed_params"] for trial in study.get_trials(states=(TrialState.WAITING,))]


def test_the_storage_is_the_study_folders_journal_under_the_open_lock(tmp_path):
    # writers lock the journal with an O_EXCL lock file, which NFS v3 and later create atomically
    journal = str(tmp_path / "journal.log")
    with mock.patch("search.study.JournalFileOpenLock") as lock, \
            mock.patch("search.study.JournalFileBackend") as backend, \
            mock.patch("search.study.JournalStorage") as storage:
        opened = open_storage(tmp_path)

    assert (lock.call_args_list, backend.call_args_list, storage.call_args_list, opened) == (
        [mock.call(journal)], [mock.call(journal, lock_obj=lock.return_value)],
        [mock.call(backend.return_value)], storage.return_value)


def test_every_study_samples_with_the_protocols_tpe_settings():
    # written out, so a new Optuna version cannot change them silently
    with mock.patch("search.study.TPESampler") as tpe:
        sampler = make_sampler()

    assert (tpe.call_args_list, sampler) == (
        [mock.call(n_startup_trials=10, constant_liar=True, multivariate=True, seed=None)], tpe.return_value)


# Phase A of RQ-KMeans runs exactly its grid; the reference is one of its points
@pytest.mark.parametrize("grid, reference", [(None, None), (GRID, {"input": "l2", "L": 2})])
def test_phase_a_of_rqkmeans_takes_its_grid_and_nothing_else(tmp_path, grid, reference):
    with pytest.raises(ValueError, match="runs exactly its grid: give the grid and no reference"):
        init_study(tmp_path, "toys", "A", "rqkmeans", 4, reference=reference, grid=grid)


def test_only_phase_a_of_rqkmeans_takes_a_grid(tmp_path):
    # only that study runs a fixed grid; the recommender search on RQ-KMeans SIDs searches a space
    source = _sid_source(tmp_path / "toys/A-rqkmeans/trial_0003", dataclasses.replace(SOURCE, quantizer="rqkmeans"))

    with pytest.raises(ValueError, match="takes no grid"):
        init_study(tmp_path, "toys", "B", "rqkmeans", 4, grid=GRID, semids_from=source)


def test_a_study_prunes_nothing_at_init_and_at_load(tmp_path):
    # the journal stores no pruner, so the load must build it again
    created = init_study(tmp_path, "toys", "A", "rqvae", 30)
    loaded = load_study(tmp_path, "toys", "A", "rqvae")

    assert [type(s.pruner) for s in (created, loaded)] == [NopPruner, NopPruner]


def test_a_loaded_study_samples_with_the_protocols_sampler(tmp_path):
    # the journal stores no sampler either; Optuna's own default is a TPESampler too, so only the identity shows it
    init_study(tmp_path, "toys", "A", "rqvae", 30)

    with mock.patch("search.study.make_sampler") as make:
        loaded = load_study(tmp_path, "toys", "A", "rqvae")

    assert loaded.sampler is make.return_value


def test_init_names_the_study_after_its_folder_and_keeps_its_journal_there(tmp_path):
    # export and workers find a study by its folder and open it by this name
    study = init_study(tmp_path, "toys", "A", "rqvae", 30)

    assert (study.study_name, (tmp_path / "toys/A-rqvae/journal.log").exists()) == ("toys/A-rqvae", True)


# budget | why refused
# 0      | no trial would ever run
# "30"   | a CLI string: every worker's slots_left would raise TypeError
@pytest.mark.parametrize("budget", [0, "30"])
def test_the_budget_is_a_positive_int(tmp_path, budget):
    with pytest.raises(ValueError, match="the budget must be a positive int"):
        init_study(tmp_path, "toys", "A", "rqvae", budget)


def test_a_grid_study_records_its_number_of_points(tmp_path):
    # slots_left caps a grid study at its waiting points by this attr
    study = init_study(tmp_path, "toys", "A", "rqkmeans", 4, grid=GRID)

    assert study.user_attrs == {"grid_points": 4, "budget": 4}


def test_init_writes_a_maximizing_study_with_its_budget_and_the_reference_as_first_trial(tmp_path):
    study = init_study(tmp_path, "toys", "A", "rqvae", 30, reference={"lr": 0.01})

    assert (study.direction, study.user_attrs, _waiting(study)) == (
        StudyDirection.MAXIMIZE, {"budget": 30}, [{"lr": 0.01}])


def test_a_phase_b_study_records_its_sids_as_an_absolute_path(tmp_path, monkeypatch):
    # workers on other hosts, in other folders, read it
    monkeypatch.chdir(tmp_path)
    _sid_source(tmp_path / "toys/A-rqvae/trial_0003")

    study = init_study(tmp_path, "toys", "B", "rqvae", 20, semids_from="toys/A-rqvae/trial_0003")

    assert study.user_attrs == {"budget": 20, "semids_from": str(tmp_path / "toys/A-rqvae/trial_0003")}


# Phase B trains only the recommender on one Phase A trial's SIDs; Phase A fits its own quantizer
@pytest.mark.parametrize("phase, semids_from", [("A", "/s/toys/A-rqvae/trial_0003"), ("B", None)])
def test_semids_from_is_given_exactly_for_phase_b(tmp_path, phase, semids_from):
    with pytest.raises(ValueError, match="Phase B study needs semids_from"):
        init_study(tmp_path, "toys", phase, "rqvae", 20, semids_from=semids_from)


def test_a_phase_b_study_refuses_an_unusable_sid_source(tmp_path):
    # the check itself (wrong cell, not complete, no SIDs) is the rerun queue's too: tests for search/trial_files.py
    source = _sid_source(tmp_path / "toys/A-rqvae/trial_0003", semids=False)

    with pytest.raises(ValueError, match="holds no semids.pt"):
        init_study(tmp_path, "toys", "B", "rqvae", 20, semids_from=source)


def test_a_rerun_phase_gets_no_study(tmp_path):
    with pytest.raises(ValueError, match="phase must be A or B"):
        init_study(tmp_path, "toys", "confirm", "rqvae", 3)


def test_init_refuses_an_existing_study_and_enqueues_nothing_more(tmp_path):
    init_study(tmp_path, "toys", "A", "rqvae", 30, reference={"lr": 0.01})

    with pytest.raises(ValueError, match="holds this study already"):
        init_study(tmp_path, "toys", "A", "rqvae", 30, reference={"lr": 0.01})

    assert _waiting(load_study(tmp_path, "toys", "A", "rqvae")) == [{"lr": 0.01}]


def test_init_refuses_a_folder_with_trial_folders_of_an_earlier_study(tmp_path):
    # the old journal was deleted: a new trial 0 would fail at the used trial_0000 and the export would show the old run
    (tmp_path / "toys" / "A-rqvae" / "trial_0000").mkdir(parents=True)

    with pytest.raises(ValueError, match="A-rqvae holds trial folders already: a new study's trials would collide"):
        init_study(tmp_path, "toys", "A", "rqvae", 30, reference={"lr": 0.01})

    assert not (tmp_path / "toys" / "A-rqvae" / "journal.log").exists()


def test_a_grid_study_enqueues_every_grid_point_once(tmp_path):
    # each enqueued trial is taken by exactly one worker
    study = init_study(tmp_path, "toys", "A", "rqkmeans", 4, grid=GRID)

    assert _waiting(study) == GRID_POINTS


# 4 grid points: a smaller budget leaves points waiting for good, a larger one would run trials beyond the grid
@pytest.mark.parametrize("budget", [3, 5])
def test_a_grid_study_takes_its_number_of_points_as_budget(tmp_path, budget):
    with pytest.raises(ValueError, match="runs each of its 4 points once"):
        init_study(tmp_path, "toys", "A", "rqkmeans", budget, grid=GRID)


# one refusal per kind of check: the grid, and the SID source (here a folder that does not exist)
@pytest.mark.parametrize("phase, quantizer, semids_from, refusal", [
    ("A", "rqkmeans", None, "runs exactly its grid"),
    ("B", "rqvae", "missing/trial_0003", "is no trial folder"),
])
def test_a_refused_init_leaves_no_study_folder(tmp_path, monkeypatch, phase, quantizer, semids_from, refusal):
    # a folder with an empty journal would look like a study to the export and to the workers
    monkeypatch.chdir(tmp_path)  # the source path is relative, so it stays inside tmp_path
    root = tmp_path / "search"
    with pytest.raises(ValueError, match=refusal):
        init_study(root, "toys", phase, quantizer, 4, semids_from=semids_from)

    assert not root.exists()


def test_init_sets_the_budget_only_after_the_first_trials_wait(tmp_path):
    # a worker that loads the study in between finds no slot, instead of asking a trial before the grid or the reference
    budget_seen, enqueue = [], optuna.Study.enqueue_trial

    def recording(study, params, *args, **kwargs):
        budget_seen.append("budget" in study.user_attrs)
        return enqueue(study, params, *args, **kwargs)

    with mock.patch.object(optuna.Study, "enqueue_trial", recording):
        init_study(tmp_path, "toys", "A", "rqkmeans", 4, grid=GRID)

    assert budget_seen == [False] * 4


def _study(budget):
    # in memory, named as a journal study is: slots_left finds the trial folders under root / study name
    study = optuna.create_study(study_name="toys/A-rqvae", direction="maximize")
    study.set_user_attr("budget", budget)
    return study


def _running(study, root, beat_age):
    trial = study.ask()
    folder = trial_folder(root / study.study_name, trial.number)
    folder.mkdir(parents=True)
    # the reaper reads only "time"; the heartbeat also writes host and pid
    (folder / "heartbeat").write_text(json.dumps({"time": (NOW - beat_age).isoformat()}))


# trial                       | uses a slot | why
# COMPLETE                    | yes         | a run with a result
# PRUNED                      | yes         | a run with a partial result (no study prunes; counted should one)
# FAIL, failure "infeasible"  | yes         | deterministic: a retry would fail again, so the config counts as tried
# FAIL, failure "crash"       | no          | retried by the worker
# FAIL, no failure (reaper's) | no          | retried by the reaper
# WAITING                     | no          | an enqueued retry or reference must still run when the rest is used up
@pytest.mark.parametrize("state, user_attrs, uses", [
    (TrialState.COMPLETE, {}, True),
    (TrialState.PRUNED, {}, True),
    (TrialState.FAIL, {"failure": "infeasible"}, True),
    (TrialState.FAIL, {"failure": "crash"}, False),
    (TrialState.FAIL, {}, False),
    (TrialState.WAITING, {}, False),
])
def test_a_trial_that_is_not_running_uses_a_slot_only_if_it_used_up_its_config(tmp_path, state, user_attrs, uses):
    trial = create_trial(state=state, value=0.1 if state == TrialState.COMPLETE else None, user_attrs=user_attrs)

    assert uses_slot(trial, tmp_path, NOW) == uses


# heartbeat age | uses a slot | why
# 1 min         | yes         | its worker lives
# 16 min        | no          | older than the 15 min grace: a zombie must not block the budget
@pytest.mark.parametrize("beat_age, uses", [(timedelta(minutes=1), True), (timedelta(minutes=16), False)])
def test_a_running_trial_uses_a_slot_while_its_worker_lives(tmp_path, beat_age, uses):
    study = _study(3)
    _running(study, tmp_path, beat_age)

    assert uses_slot(study.trials[0], tmp_path / study.study_name, NOW) == uses


def test_slots_left_reads_the_heartbeats_in_the_study_folder(tmp_path):
    # the trial folders lie under root / study name. A zombie (beat 16 min old) frees its slot: 3. Read elsewhere, no
    # beat is found and the trial is judged by its start, the wall clock after NOW, so it would count as live: 2
    study = _study(3)
    _running(study, tmp_path, timedelta(minutes=16))

    assert slots_left(study, tmp_path, NOW) == 3


def test_the_budget_is_read_from_the_study(tmp_path):
    # extending 30 -> 40 trials changes the study attr, not the code
    study = _study(3)
    study.add_trial(create_trial(state=TrialState.COMPLETE, value=0.1))
    study.set_user_attr("budget", 4)

    assert slots_left(study, tmp_path, NOW) == 3


def test_an_overshoot_shows_as_negative_slots(tmp_path):
    # two workers took the last slot together; the overshoot stays visible instead of being cut to 0
    study = _study(1)
    for _ in range(2):
        study.add_trial(create_trial(state=TrialState.COMPLETE, value=0.1))

    assert slots_left(study, tmp_path, NOW) == -1


def test_slots_left_refuses_a_naive_now(tmp_path):
    # heartbeats are UTC with an offset: a naive time would fail only at the first running trial, hours later
    with pytest.raises(ValueError, match="now must be timezone-aware"):
        slots_left(_study(3), tmp_path, datetime(2026, 11, 30, 12, 0))


def test_uses_slot_refuses_a_naive_now_also_for_a_finished_trial(tmp_path):
    # the worker's guard calls it on its own; a naive time must fail at once, not at the first running trial
    with pytest.raises(ValueError, match="now must be timezone-aware"):
        uses_slot(create_trial(state=TrialState.COMPLETE, value=0.1), tmp_path, datetime(2026, 11, 30, 12, 0))


def test_a_study_without_a_budget_has_no_slot(tmp_path):
    # init sets the budget last, so the study is not ready yet
    assert slots_left(optuna.create_study(direction="maximize"), tmp_path, NOW) == 0


# grid study, budget 4                                | budget - used | waiting | slots
# 1 complete, 2 crashed with no retry left, 1 waiting | 3             | 1       | 1: a second trial would repeat a point
# 3 complete, 2 waiting (one enqueued by hand)        | 1             | 2       | 1: the budget still caps
@pytest.mark.parametrize("complete, crashed, waiting, slots", [(1, 2, 1, 1), (3, 0, 2, 1)])
def test_a_grid_study_has_no_slot_beyond_its_waiting_points_or_its_budget(tmp_path, complete, crashed, waiting, slots):
    study = _study(4)
    study.set_user_attr("grid_points", 4)
    for _ in range(complete):
        study.add_trial(create_trial(state=TrialState.COMPLETE, value=0.1))
    for _ in range(crashed):
        study.add_trial(create_trial(state=TrialState.FAIL, user_attrs={"failure": "crash"}))
    for point in GRID_POINTS[:waiting]:
        study.enqueue_trial(point)

    assert slots_left(study, tmp_path, NOW) == slots
