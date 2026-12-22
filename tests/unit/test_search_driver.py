"""
Tests for search_driver.py on journals in tmp_path, with the repo's search configs; work, confirm and final run with
run_trial and git mocked.
"""
import socket
from unittest.mock import Mock

import optuna
import pytest
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState

import search_driver
from search import spaces
from search.stages import TrialSpec
from search_driver import confirm, final, init, work

# the protocol's references (search_protocol.md), written out so a changed reference fails here
RQVAE_REFERENCE = {"lr": 1e-2, "beta": 0.25, "latent": 32}
RECOMMENDER_REFERENCE = {"lr": 5e-4, "dropout": 0.1, "weight_decay": 1e-6, "size": "S"}
# no reference: a second fixed start, since random trials rarely give size M a low lr, dropout and weight decay at once
SIZE_M_START = {"lr": 3e-4, "dropout": 0.1, "weight_decay": 5e-5, "size": "M"}
SASREC_REFERENCE = {"lr": 1e-3, "dropout": 0.5, "log2_hidden": 6, "blocks": 2, "log2_heads": 0}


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


def test_a_phase_b_study_starts_with_the_reference_and_a_size_m_model_to_be_trained(tmp_path):
    # the Phase A trial ran the same reference, but at a constant learning rate: its value 0.05 is not taken over
    _phase_a_with(tmp_path, (0.05, TrialState.COMPLETE))

    study = init(tmp_path, "toys", "B", "rqvae", a_trial=0)

    assert [(trial.state, trial.value) for trial in study.trials] == [(TrialState.WAITING, None)] * 2
    assert [_run(study, "B", "rqvae", 0.06) for _ in range(2)] == [RECOMMENDER_REFERENCE, SIZE_M_START]


def test_a_phase_b_study_records_the_phase_a_trial_whose_sids_it_uses(tmp_path):
    # trial 0 is neither the last nor the best one
    _phase_a_with(tmp_path, (0.05, TrialState.COMPLETE), (0.07, TrialState.COMPLETE))

    study = init(tmp_path, "toys", "B", "rqvae", a_trial=0)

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

    with pytest.raises(ValueError) as raised:
        init(tmp_path, "toys", "B", "rqvae", a_trial=a_trial)

    assert str(raised.value) == f"A-rqvae trial {a_trial} is no complete trial"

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
    ("toys", "A", 3, "Phase A and S take none"),  # Phase A fits its own quantizer
    ("beauty", "A", None, "no search configs"),
])
def test_a_study_whose_trials_could_not_run_is_refused_before_any_journal(tmp_path, dataset, phase, a_trial, message):
    with pytest.raises(ValueError, match=message):
        init(tmp_path, dataset, phase, "rqvae", a_trial=a_trial)

    assert list(tmp_path.rglob("journal.log")) == []


# ---- work -------------------------------------------------------------------------------------------------------

@pytest.fixture
def run_trial(monkeypatch):
    """run_trial, mocked; a test sets its outcomes (values or exceptions) as side_effect."""
    mock = Mock(return_value=0.05)
    monkeypatch.setattr(search_driver.stages, "run_trial", mock)
    return mock


@pytest.fixture
def git(monkeypatch):
    """A clean tree at commit abc; a test sets `status` for uncommitted changes."""
    state = {"status": ""}
    # keyed by the whole command, so a check that also counted untracked files would find no answer
    monkeypatch.setattr(search_driver, "_git", lambda *args: {
        ("status", "--porcelain", "--untracked-files=no"): state["status"], ("rev-parse", "HEAD"): "abc\n"}[args])
    return state


@pytest.fixture
def cleaned(monkeypatch):
    """W&B and the torch clean-up calls, mocked; no W&B run is open unless a test opens one."""
    found = {"wandb": Mock(run=None), "empty_cache": Mock(), "reset": Mock()}
    monkeypatch.setattr(search_driver, "wandb", found["wandb"])
    monkeypatch.setattr(search_driver.torch.cuda, "empty_cache", found["empty_cache"])
    monkeypatch.setattr(search_driver.torch.compiler, "reset", found["reset"])
    return found


def _states(study):
    return [trial.state for trial in study.trials]


def _work(tmp_path, phase="A", quantizer="rqvae", trials=None):
    work(tmp_path, "toys", phase, quantizer, trials)
    return optuna.load_study(study_name=f"{phase}-{quantizer}", storage=_journal(tmp_path / "toys"))


def test_a_worker_stops_at_the_budget_of_complete_and_pruned_trials(tmp_path, run_trial, git, cleaned, monkeypatch):
    # infeasible (pruned) counts, a crash does not: the budget of 3 is reached at the fourth trial
    monkeypatch.setitem(search_driver.TRIALS, "A", 3)
    init(tmp_path, "toys", "A", "rqvae")
    run_trial.side_effect = [0.1, RuntimeError("boom"), optuna.TrialPruned(), 0.2]

    study = _work(tmp_path)

    assert _states(study) == [TrialState.COMPLETE, TrialState.FAIL, TrialState.PRUNED, TrialState.COMPLETE]


def test_a_worker_with_a_trial_limit_stops_before_the_budget(tmp_path, run_trial, git, cleaned):
    init(tmp_path, "toys", "A", "rqvae")  # budget 30

    search_driver.main(["work", "--root", str(tmp_path), "--dataset", "toys", "--phase", "A", "--quantizer", "rqvae",
                        "--trials", "1"])

    study = optuna.load_study(study_name="A-rqvae", storage=_journal(tmp_path / "toys"))
    assert _states(study) == [TrialState.COMPLETE]


def test_the_budget_stops_a_worker_before_its_trial_limit(tmp_path, run_trial, git, cleaned, monkeypatch):
    monkeypatch.setitem(search_driver.TRIALS, "A", 1)
    init(tmp_path, "toys", "A", "rqvae")

    study = _work(tmp_path, trials=5)

    assert _states(study) == [TrialState.COMPLETE]


def test_a_worker_started_on_a_full_study_runs_nothing(tmp_path, run_trial, git, cleaned, monkeypatch):
    # the pruned trial counts: 2 of 2
    monkeypatch.setitem(search_driver.TRIALS, "A", 2)
    init(tmp_path, "toys", "A", "rqvae")
    run_trial.side_effect = [0.1, optuna.TrialPruned()]
    study = _work(tmp_path)

    with pytest.raises(ValueError) as raised:
        _work(tmp_path, trials=1)

    assert str(raised.value) == "A-rqvae of toys already has its 2 trials"
    assert _states(study) == [TrialState.COMPLETE, TrialState.PRUNED]


def test_a_worker_stops_after_three_failed_trials_in_a_row(tmp_path, run_trial, git, cleaned):
    # the complete third trial resets the count; the budget of 30 is never reached
    init(tmp_path, "toys", "A", "rqvae")
    run_trial.side_effect = [RuntimeError("1"), RuntimeError("2"), 0.1, RuntimeError("4"), RuntimeError("5"),
                             RuntimeError("6")]

    study = _work(tmp_path)

    assert _states(study) == [TrialState.FAIL, TrialState.FAIL, TrialState.COMPLETE] + [TrialState.FAIL] * 3


def test_an_rqkmeans_worker_runs_one_enqueued_point_whatever_its_trial_limit(tmp_path, run_trial, git, cleaned):
    init(tmp_path, "toys", "A", "rqkmeans")

    _work(tmp_path, quantizer="rqkmeans")
    study = _work(tmp_path, quantizer="rqkmeans", trials=5)

    # two workers, two points: the other two still wait; points are taken in the order init enqueued them
    assert _states(study) == [TrialState.COMPLETE] * 2 + [TrialState.WAITING] * 2
    assert [call.args[0].quantizer_overrides for call in run_trial.call_args_list] == [
        {"data.input_normalization": "l2", "model.normalize_residuals": True},
        {"data.input_normalization": "l2", "model.normalize_residuals": False}]


def test_an_rqkmeans_worker_without_a_waiting_point_runs_nothing(tmp_path, run_trial, git, cleaned):
    init(tmp_path, "toys", "A", "rqkmeans")
    for _ in range(4):
        _work(tmp_path, quantizer="rqkmeans")

    with pytest.raises(ValueError) as raised:
        _work(tmp_path, quantizer="rqkmeans")

    assert str(raised.value) == "A-rqkmeans of toys has no waiting point"

    assert run_trial.call_count == 4


def test_a_phase_a_trial_fits_the_sampled_quantizer_with_the_search_seed(tmp_path, run_trial, git, cleaned,
                                                                        monkeypatch):
    monkeypatch.setitem(search_driver.TRIALS, "A", 1)
    init(tmp_path, "toys", "A", "rqvae")  # trial 0 is the reference: lr 1e-2, beta 0.25, latent 32

    _work(tmp_path)

    [(spec, folder, _)] = [call.args for call in run_trial.call_args_list]
    assert spec == TrialSpec(
        dataset="toys", quantizer="rqvae", phase="A",
        quantizer_overrides={"train.learning_rate": 1e-2, "model.beta": 0.25, "model.latent_dimension": 32},
        recommender_overrides={}, seed=42, semids_from=None, run_test=False)
    assert folder == tmp_path / "toys" / "A-rqvae" / "trial_0000"


def test_a_phase_b_trial_trains_on_the_sids_of_its_phase_a_trial(tmp_path, run_trial, git, cleaned, monkeypatch):
    # trial 7 of Phase A is the source; Phase B's trial 0 is its enqueued reference, size S: 128, 1024, 6 heads
    _phase_a_with(tmp_path, *[(0.01, TrialState.COMPLETE)] * 8)
    init(tmp_path, "toys", "B", "rqvae", a_trial=7)
    monkeypatch.setitem(search_driver.TRIALS, "B", 1)

    _work(tmp_path, phase="B")

    [(spec, folder, _)] = [call.args for call in run_trial.call_args_list]
    assert spec == TrialSpec(
        dataset="toys", quantizer="rqvae", phase="B", quantizer_overrides={},
        recommender_overrides={"seq2seq.use_lr_scheduler": True,
                               "seq2seq.learning_rate": 5e-4, "seq2seq.dropout": 0.1, "seq2seq.weight_decay": 1e-6,
                               "seq2seq.d_model": 128, "seq2seq.d_ff": 1024, "seq2seq.num_heads": 6},
        seed=42, semids_from=str(tmp_path / "toys" / "A-rqvae" / "trial_0007"),
        run_test=False)
    assert folder == tmp_path / "toys" / "B-rqvae" / "trial_0000"


def test_a_trial_records_its_host_gpu_and_commit(tmp_path, run_trial, git, cleaned, monkeypatch):
    monkeypatch.setitem(search_driver.TRIALS, "A", 1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    init(tmp_path, "toys", "A", "rqvae")

    study = _work(tmp_path)

    assert study.trials[0].user_attrs == {"host": socket.gethostname(), "gpu": "3", "commit": "abc"}


def test_a_dirty_tree_runs_no_trial(tmp_path, run_trial, git, cleaned):
    git["status"] = " M search/stages.py"
    init(tmp_path, "toys", "A", "rqvae")

    with pytest.raises(RuntimeError) as raised:
        _work(tmp_path)

    assert str(raised.value) == f"uncommitted changes in {search_driver.REPO}:\n M search/stages.py"

    run_trial.assert_not_called()
    assert _states(optuna.load_study(study_name="A-rqvae", storage=_journal(tmp_path / "toys"))) == \
        [TrialState.WAITING]


def _crash_with_open_run_then_finish(wandb):
    """Runner outcomes: trial 0 crashes with its W&B run open, trial 1 ends normally."""
    outcomes = iter(["crash", 0.1])

    def run(*args):
        outcome = next(outcomes)
        if outcome == "crash":
            wandb.run = Mock()
            raise RuntimeError("boom")
        return outcome
    return run


def test_a_wandb_run_left_open_by_a_crash_is_finished_as_failed(tmp_path, run_trial, git, cleaned, monkeypatch):
    # budget 1: the crash does not count, so the worker runs trial 1 too
    monkeypatch.setitem(search_driver.TRIALS, "A", 1)
    init(tmp_path, "toys", "A", "rqvae")
    wandb = cleaned["wandb"]
    wandb.finish.side_effect = lambda exit_code: setattr(wandb, "run", None)
    run_trial.side_effect = _crash_with_open_run_then_finish(wandb)

    _work(tmp_path)

    # once: after trial 1 no run is open
    wandb.finish.assert_called_once_with(exit_code=1)


def test_the_cuda_cache_and_the_compiler_are_reset_after_every_trial(tmp_path, run_trial, git, cleaned, monkeypatch):
    # budget 1: the crash does not count, so the worker runs two trials
    monkeypatch.setitem(search_driver.TRIALS, "A", 1)
    init(tmp_path, "toys", "A", "rqvae")
    run_trial.side_effect = [RuntimeError("boom"), 0.1]

    _work(tmp_path)

    assert (cleaned["empty_cache"].call_count, cleaned["reset"].call_count) == (2, 2)


# ---- confirm and final ------------------------------------------------------------------------------------------

# a Phase A and a Phase B trial with other values than the references, so each override shows where it came from
A_TRIAL = {"lr": 5e-3, "beta": 1.0, "latent": 64}
B_TRIAL = {"lr": 1e-3, "dropout": 0.2, "weight_decay": 1e-4, "size": "M"}


def _studies(tmp_path, phase_b=False):
    """
    A-rqvae with A_TRIAL as trial 3 (trial 0 the reference, trials 1-2 sampled); with phase_b also B-rqvae from it,
    B_TRIAL as trial 2 (trials 0-1 the start points).
    """
    study = _phase_a_with(tmp_path, *[(0.01, TrialState.COMPLETE)] * 3)
    study.enqueue_trial(A_TRIAL)
    _run(study, "A", "rqvae", 0.05)
    if phase_b:
        study = init(tmp_path, "toys", "B", "rqvae", a_trial=3)
        for _ in range(2):
            _run(study, "B", "rqvae", 0.01)
        study.enqueue_trial(B_TRIAL)
        _run(study, "B", "rqvae", 0.05)
    return study


def test_a_phase_a_confirmation_reruns_the_whole_trial_with_its_seed(tmp_path, run_trial, git):
    _studies(tmp_path)

    confirm(tmp_path, "toys", "A", "rqvae", 3, 7)

    [(spec, folder, fixed)] = [call.args for call in run_trial.call_args_list]
    assert spec == TrialSpec(
        dataset="toys", quantizer="rqvae", phase="confirm",
        quantizer_overrides={"train.learning_rate": 5e-3, "model.beta": 1.0, "model.latent_dimension": 64},
        recommender_overrides={}, seed=7, semids_from=None, run_test=False)
    assert folder == tmp_path / "toys" / "A-rqvae" / "trial_0003_seed7"
    assert fixed.params == A_TRIAL


def _sids(folder):
    """What the Phase A confirmation's Stage 1 leaves behind."""
    folder.mkdir(parents=True)
    (folder / "semids.pt").touch()


def test_a_phase_b_confirmation_trains_on_the_sids_of_its_phase_a_trial_with_the_same_seed(tmp_path, run_trial, git):
    _studies(tmp_path, phase_b=True)
    _sids(tmp_path / "toys" / "A-rqvae" / "trial_0003_seed7")

    confirm(tmp_path, "toys", "B", "rqvae", 2, 7)

    [(spec, folder, _)] = [call.args for call in run_trial.call_args_list]
    # model size M: d_model 256, d_ff 2048, 12 heads
    assert spec == TrialSpec(
        dataset="toys", quantizer="rqvae", phase="confirm", quantizer_overrides={},
        recommender_overrides={"seq2seq.use_lr_scheduler": True,
                               "seq2seq.learning_rate": 1e-3, "seq2seq.dropout": 0.2, "seq2seq.weight_decay": 1e-4,
                               "seq2seq.d_model": 256, "seq2seq.d_ff": 2048, "seq2seq.num_heads": 12},
        seed=7, semids_from=str(tmp_path / "toys" / "A-rqvae" / "trial_0003_seed7"),
        run_test=False)
    assert folder == tmp_path / "toys" / "B-rqvae" / "trial_0002_seed7"


# 42 is the search seed and a final seed: its folder names it too
@pytest.mark.parametrize("seed", [7, 42])
def test_a_final_run_fits_the_phase_a_trial_anew_and_trains_the_phase_b_trial_twice_as_long(tmp_path, run_trial, git,
                                                                                            seed):
    _studies(tmp_path, phase_b=True)

    final(tmp_path, "toys", "rqvae", 2, seed)

    [(spec, folder, _)] = [call.args for call in run_trial.call_args_list]
    # each stage gets its own trial's lr (5e-3 and 1e-3); 2942 epochs = 2 x Toys' 1471 = 200k steps
    assert spec == TrialSpec(
        dataset="toys", quantizer="rqvae", phase="final",
        quantizer_overrides={"train.learning_rate": 5e-3, "model.beta": 1.0, "model.latent_dimension": 64},
        recommender_overrides={"seq2seq.use_lr_scheduler": True,
                               "seq2seq.learning_rate": 1e-3, "seq2seq.dropout": 0.2, "seq2seq.weight_decay": 1e-4,
                               "seq2seq.d_model": 256, "seq2seq.d_ff": 2048, "seq2seq.num_heads": 12,
                               "seq2seq.num_epochs": 2942},
        seed=seed, semids_from=None, run_test=True)
    assert folder == tmp_path / "toys" / "final-rqvae" / f"trial_0002_seed{seed}"


def test_a_phase_b_confirmation_without_the_sids_of_its_seed_creates_no_folder(tmp_path, run_trial, git):
    # the Phase A trial was not confirmed with seed 7, or its Stage 1 overflowed
    _studies(tmp_path, phase_b=True)

    with pytest.raises(FileNotFoundError) as raised:
        confirm(tmp_path, "toys", "B", "rqvae", 2, 7)

    assert str(raised.value) == (f"no SIDs in {tmp_path / 'toys' / 'A-rqvae' / 'trial_0003_seed7'}: "
                                 "confirm the Phase A trial with seed 7 first")
    run_trial.assert_not_called()


def _confirm_a(root, number):
    confirm(root, "toys", "A", "rqvae", number, 7)


def _final(root, number):
    final(root, "toys", "rqvae", number, 1)


# the told trial follows the fixture's: A trial 4 after A trials 0-3, B trial 3 after B trials 0-2
@pytest.mark.parametrize("phase, report, state, number, rerun", [
    ("A", 0.04, TrialState.PRUNED, 4, _confirm_a),  # pruned after a report: Optuna stores 0.04 as its value
    ("A", None, TrialState.FAIL, 4, _confirm_a),  # a crash
    ("A", 0.04, TrialState.COMPLETE, -1, _confirm_a),  # complete, but -1 is no trial number
    ("B", 0.04, TrialState.PRUNED, 3, _final),  # the B trial of a final run
])
def test_only_a_complete_trial_is_rerun(tmp_path, run_trial, git, phase, report, state, number, rerun):
    study = _studies(tmp_path, phase_b=phase == "B")
    trial = study.ask()
    spaces.space(phase, "rqvae")(trial)
    if report is not None:
        trial.report(report, step=68)
    study.tell(trial, report if state == TrialState.COMPLETE else None, state=state)

    with pytest.raises(ValueError) as raised:
        rerun(tmp_path, number)

    assert str(raised.value) == f"{phase}-rqvae trial {number} is no complete trial"
    run_trial.assert_not_called()


@pytest.mark.parametrize("rerun, number", [(_confirm_a, 3), (_final, 2)])
def test_a_dirty_tree_reruns_nothing(tmp_path, run_trial, git, rerun, number):
    _studies(tmp_path, phase_b=True)
    git["status"] = " M search/stages.py"

    with pytest.raises(RuntimeError) as raised:
        rerun(tmp_path, number)

    assert str(raised.value) == f"uncommitted changes in {search_driver.REPO}:\n M search/stages.py"
    run_trial.assert_not_called()


# ---- the SASRec baseline: phase S ----------------------------------------------------------------------------

SASREC_TRIAL = {"lr": 2e-3, "dropout": 0.2, "log2_hidden": 7, "blocks": 3, "log2_heads": 2}
SASREC_OVERRIDES = {"sasrec.learning_rate": 2e-3, "sasrec.dropout": 0.2, "sasrec.hidden_dim": 128,
                    "sasrec.num_blocks": 3, "sasrec.num_heads": 4}


def _sasrec_study(tmp_path):
    """S-sasrec with its reference as trial 0 and SASREC_TRIAL as trial 1."""
    study = init(tmp_path, "toys", "S", "sasrec")
    _run(study, "S", "sasrec", 0.01)
    study.enqueue_trial(SASREC_TRIAL)
    _run(study, "S", "sasrec", 0.05)
    return study


def test_a_sasrec_study_starts_with_its_reference_in_the_datasets_journal(tmp_path):
    study = init(tmp_path, "toys", "S", "sasrec")

    loaded = optuna.load_study(study_name="S-sasrec", storage=_journal(tmp_path / "toys"))
    assert [trial.state for trial in loaded.trials] == [TrialState.WAITING]
    assert _run(study, "S", "sasrec", 0.05) == SASREC_REFERENCE


def test_sasrec_gets_the_search_trials_of_a_sid_model():
    # a SID model gets Phase A and Phase B; SASRec has only its recommender to tune
    assert search_driver.TRIALS["S"] == search_driver.TRIALS["A"] + search_driver.TRIALS["B"] == 50


def test_a_sasrec_trial_trains_the_trials_model_on_item_ids_with_the_search_seed(tmp_path, run_trial, git, cleaned,
                                                                                 monkeypatch):
    monkeypatch.setitem(search_driver.TRIALS, "S", 1)
    init(tmp_path, "toys", "S", "sasrec")

    work(tmp_path, "toys", "S", "sasrec")

    [(spec, folder, _)] = [call.args for call in run_trial.call_args_list]
    # trial 0 is the enqueued reference; 42 is the search seed; no SIDs to train on
    assert spec == TrialSpec(dataset="toys", quantizer="sasrec", phase="S", quantizer_overrides={},
                             recommender_overrides={"sasrec.learning_rate": 1e-3, "sasrec.dropout": 0.5,
                                                    "sasrec.hidden_dim": 64, "sasrec.num_blocks": 2,
                                                    "sasrec.num_heads": 1},
                             seed=42, semids_from=None, run_test=False)
    assert folder == tmp_path / "toys" / "S-sasrec" / "trial_0000"


def test_a_sasrec_confirmation_reruns_the_trial_with_its_seed(tmp_path, run_trial, git):
    _sasrec_study(tmp_path)

    confirm(tmp_path, "toys", "S", "sasrec", 1, 7)

    [(spec, folder, fixed)] = [call.args for call in run_trial.call_args_list]
    assert spec == TrialSpec(dataset="toys", quantizer="sasrec", phase="confirm", quantizer_overrides={},
                             recommender_overrides=SASREC_OVERRIDES, seed=7, semids_from=None, run_test=False)
    assert folder == tmp_path / "toys" / "S-sasrec" / "trial_0001_seed7"
    assert fixed.params == SASREC_TRIAL


def test_a_sasrec_final_trains_the_trial_twice_as_long_and_tests_it(tmp_path, run_trial, git):
    _sasrec_study(tmp_path)

    final(tmp_path, "toys", "sasrec", 1, 7)

    [(spec, folder, fixed)] = [call.args for call in run_trial.call_args_list]
    # 2942 epochs = 2 x the 1471 of a Toys search trial, as for the SID finals
    assert spec == TrialSpec(dataset="toys", quantizer="sasrec", phase="final", quantizer_overrides={},
                             recommender_overrides={**SASREC_OVERRIDES, "sasrec.num_epochs": 2942},
                             seed=7, semids_from=None, run_test=True)
    assert folder == tmp_path / "toys" / "final-sasrec" / "trial_0001_seed7"
    assert fixed.params == SASREC_TRIAL


def test_a_sasrec_study_is_created_from_the_command_line(tmp_path):
    search_driver.main(["init", "--root", str(tmp_path), "--dataset", "toys", "--phase", "S", "--quantizer", "sasrec"])

    loaded = optuna.load_study(study_name="S-sasrec", storage=_journal(tmp_path / "toys"))
    assert [trial.state for trial in loaded.trials] == [TrialState.WAITING]

