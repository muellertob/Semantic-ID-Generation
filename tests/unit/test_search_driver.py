"""
Tests for search_driver.py on journals in tmp_path, with the repo's search configs.
"""
import optuna
import pytest
from optuna.distributions import CategoricalDistribution, FloatDistribution
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState

from search import spaces
from search_driver import init, storage

# the protocol's references (search_protocol.md), written out so a changed reference fails here
RQVAE_REFERENCE = {"lr": 1e-2, "beta": 0.25, "latent": 32}
RECOMMENDER_REFERENCE = {"lr": 5e-4, "dropout": 0.1, "weight_decay": 1e-6, "size": "S"}


@pytest.fixture(autouse=True)
def quiet_optuna():
    optuna.logging.set_verbosity(optuna.logging.WARNING)


def _journal(folder):
    # opened by path, not through search_driver.storage, so the journal's place is checked
    return JournalStorage(JournalFileBackend(str(folder / "journal.log")))


def _run(study, phase, quantizer, value=None, state=TrialState.COMPLETE):
    """Take the next trial as a worker would, sample its space, and end it; returns its params."""
    trial = study.ask()
    spaces.space(phase, quantizer)(trial)
    study.tell(trial, value, state=state)
    return trial.params


def _phase_a_with(tmp_path, *outcomes):
    """The toys / rqvae Phase A study with one finished trial per (value, state)."""
    study = init(tmp_path, "toys", "A", "rqvae")
    for value, state in outcomes:
        _run(study, "A", "rqvae", value, state)
    return study


def test_a_phase_a_study_starts_with_the_reference(tmp_path):
    study = init(tmp_path, "toys", "A", "rqvae")

    loaded = optuna.load_study(study_name="A-rqvae", storage=_journal(tmp_path / "toys"))
    assert loaded.direction == optuna.study.StudyDirection.MAXIMIZE
    assert [trial.state for trial in loaded.trials] == [TrialState.WAITING]
    assert _run(study, "A", "rqvae", 0.05) == RQVAE_REFERENCE


def test_an_rqkmeans_phase_a_study_enqueues_its_grid(tmp_path):
    study = init(tmp_path, "toys", "A", "rqkmeans")

    # input x normalize_residuals: 2 x 2 points, each once
    taken = [_run(study, "A", "rqkmeans", 0.05) for _ in range(4)]
    assert sorted(taken, key=str) == [
        {"input": "center_l2", "normalize_residuals": False}, {"input": "center_l2", "normalize_residuals": True},
        {"input": "l2", "normalize_residuals": False}, {"input": "l2", "normalize_residuals": True}]
    assert study.get_trials(states=(TrialState.WAITING,)) == []


def test_phase_b_starts_with_the_phase_a_trial_as_its_reference_trial(tmp_path):
    # trial 1 is the later one, so a source taken by position from the end would give 0.07
    _phase_a_with(tmp_path, (0.05, TrialState.COMPLETE), (0.07, TrialState.COMPLETE))

    study = init(tmp_path, "toys", "B", "rqvae", a_trial=0)

    [first] = study.trials
    assert first.state == TrialState.COMPLETE
    assert first.value == 0.05
    assert first.params == RECOMMENDER_REFERENCE
    # the Phase B space, so TPE reads trial 0 like a sampled trial
    assert first.distributions == {"lr": FloatDistribution(1e-4, 3e-3, log=True),
                                   "dropout": CategoricalDistribution([0.1, 0.2, 0.3]),
                                   "weight_decay": FloatDistribution(1e-6, 1e-1, log=True),
                                   "size": CategoricalDistribution(["S", "M"])}
    assert study.user_attrs == {"a_trial": 0}


@pytest.mark.parametrize("report, state, a_trial", [
    (None, TrialState.PRUNED, 0),  # infeasible: pruned before any report
    (0.04, TrialState.PRUNED, 0),  # pruned after a report: Optuna stores 0.04 as its value
    (None, TrialState.FAIL, 0),  # a crash
    (0.04, TrialState.COMPLETE, -1),  # complete, but -1 is no trial number
])
def test_only_a_complete_phase_a_trial_is_a_source_and_a_refused_one_leaves_no_study(tmp_path, report, state,
                                                                                      a_trial):
    study = init(tmp_path, "toys", "A", "rqvae")
    trial = study.ask()
    if report is not None:
        trial.report(report, step=68)
    study.tell(trial, report if state == TrialState.COMPLETE else None, state=state)

    with pytest.raises(ValueError, match=f"Phase A trial {a_trial} is no complete trial"):
        init(tmp_path, "toys", "B", "rqvae", a_trial=a_trial)

    # a corrected call is not blocked by a half-made study
    assert optuna.get_all_study_names(_journal(tmp_path / "toys")) == ["A-rqvae"]


def test_the_studies_of_a_dataset_share_its_journal(tmp_path):
    init(tmp_path, "toys", "A", "rqvae")
    init(tmp_path, "toys", "A", "fsq")
    init(tmp_path, "music4all_onion", "A", "rqvae")

    assert sorted(optuna.get_all_study_names(_journal(tmp_path / "toys"))) == ["A-fsq", "A-rqvae"]
    assert optuna.get_all_study_names(_journal(tmp_path / "music4all_onion")) == ["A-rqvae"]


@pytest.mark.parametrize("dataset, phase, a_trial, message", [
    ("toys", "B", None, "Phase B needs a_trial"),  # Phase B without its source
    ("toys", "A", 3, "Phase A takes none"),  # Phase A fits its own quantizer
    ("beauty", "A", None, "no search configs"),
])
def test_a_study_whose_trials_could_not_run_is_refused_before_any_journal(tmp_path, dataset, phase, a_trial, message):
    with pytest.raises(ValueError, match=message):
        init(tmp_path, dataset, phase, "rqvae", a_trial=a_trial)

    assert list(tmp_path.rglob("journal.log")) == []
