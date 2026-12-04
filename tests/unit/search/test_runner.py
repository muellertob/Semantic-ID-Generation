"""
Tests for search/runner.py with the stage functions mocked (no GPU); the recommender config is resolved for real from
a small base, so the metric is read as in a run. Search trials are trials of an in-memory study, reruns FixedTrials.
"""
from pathlib import Path
from unittest.mock import Mock

import optuna
import pytest

from generate_semids import CollisionOverflowError
from search import stages
from search.runner import run_trial
from tests.unit.search.builders import make_spec

SPEC = make_spec(quantizer_overrides={"model.beta": 0.25}, run_test=False)
SPEC_B = make_spec(phase="B", semids_from="/search/toys/A-rqvae/trial_0003")
OVERFLOW = "Collision overflow! Max depth 2 exceeds limit 2."

RECOMMENDER_BASE_YAML = """\
seq2seq:
  checkpoint_metric:
    metric: ndcg
    k: 10
general:
  seed: 0
"""


def _record(step, ndcg, best_ndcg):
    # as the trainer sends it: the checkpoint metric ndcg@10 with its best so far
    return {"epoch": step // 68, "global_step": step, "recall@10": 0.0, "ndcg@10": ndcg, "best_ndcg@10": best_ndcg}


# The peak is neither first nor last:
# | step | ndcg@10 | best_ndcg@10 |
# |------|---------|--------------|
# | 68   | 0.30    | 0.30         |
# | 136  | 0.45    | 0.45         |
# | 204  | 0.40    | 0.45         |
CURVE = [_record(68, 0.30, 0.30), _record(136, 0.45, 0.45), _record(204, 0.40, 0.45)]


def _recommender_sending(records):
    def recommender(spec, folder, config, on_validation):
        for record in records:
            on_validation(record)
        return stages.RecommenderResult(Path(folder) / "checkpoints" / "recommender_best.pt", {})
    return recommender


@pytest.fixture
def base(tmp_path):
    path = tmp_path / "recommender_base.yaml"
    path.write_text(RECOMMENDER_BASE_YAML)
    return path


@pytest.fixture
def mocks(base, monkeypatch):
    """Mocks the stages except recommender_config; the recommender sends CURVE."""
    monkeypatch.setattr(stages, "config_parts", lambda dataset, quantizer: ([Path("unused.yaml")], [base]))
    # the quantizer stage is mocked, so no quantizer config exists to read the SID shape from
    monkeypatch.setattr(stages, "_sid_shape", lambda spec, folder: {"seq2seq.codebook_size": 256,
                                                                     "seq2seq.codebook_layers": 3})
    found = {"quantizer": Mock(), "recommender": Mock(side_effect=_recommender_sending(CURVE)), "test": Mock()}
    for name, mock in found.items():
        monkeypatch.setattr(stages, name, mock)
    return found


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "A-rqvae" / "trial_0007"


@pytest.fixture
def study():
    return optuna.create_study(direction="maximize")


def _run(spec, folder, trial):
    return run_trial(spec, folder, trial, compile=False)


def test_a_complete_run_is_worth_the_best_validation_value(mocks, folder, study):
    # not the last value 0.40
    assert _run(SPEC, folder, study.ask()) == 0.45


def test_the_trial_gets_the_current_value_at_each_step(mocks, folder, study):
    _run(SPEC, folder, study.ask())

    assert study.trials[0].intermediate_values == {68: 0.30, 136: 0.45, 204: 0.40}


def test_the_value_and_curve_use_the_checkpoint_metric_of_the_config(mocks, base, folder, study):
    # selected on recall@10 by the config; ndcg@10 peaks elsewhere, so reading it would give 0.35:
    # | step | recall@10 | ndcg@10 | best_recall@10 |
    # |------|-----------|---------|----------------|
    # | 68   | 0.6       | 0.30    | 0.6            |
    # | 136  | 0.5       | 0.35    | 0.6            |
    base.write_text(RECOMMENDER_BASE_YAML.replace("metric: ndcg", "metric: recall"))
    mocks["recommender"].side_effect = _recommender_sending([
        {"epoch": 1, "global_step": 68, "recall@10": 0.6, "ndcg@10": 0.30, "best_recall@10": 0.6},
        {"epoch": 2, "global_step": 136, "recall@10": 0.5, "ndcg@10": 0.35, "best_recall@10": 0.6}])

    assert _run(SPEC, folder, study.ask()) == 0.6
    assert study.trials[0].intermediate_values == {68: 0.6, 136: 0.5}


def test_the_value_is_the_trainers_best_checkpoint_value(mocks, folder, study):
    # a resumed run: the best checkpoint is from before the resume, above every value of this run
    # | step | ndcg@10 | best_ndcg@10 |
    # |------|---------|--------------|
    # | 68   | 0.20    | 0.50         |
    # | 136  | 0.30    | 0.50         |
    mocks["recommender"].side_effect = _recommender_sending([_record(68, 0.20, 0.50), _record(136, 0.30, 0.50)])

    assert _run(SPEC, folder, study.ask()) == 0.50


def test_the_run_is_never_stopped_even_under_a_pruner(mocks, folder):
    pruner = Mock(spec=optuna.pruners.BasePruner)
    pruner.prune.return_value = True  # would stop every run if asked
    study = optuna.create_study(direction="maximize", pruner=pruner)
    answers = []

    def recommender(spec, folder, config, on_validation):
        answers.extend(on_validation(record) for record in CURVE)
        return stages.RecommenderResult(Path(folder) / "checkpoints" / "recommender_best.pt", {})
    mocks["recommender"].side_effect = recommender

    _run(SPEC, folder, study.ask())

    assert answers == [False, False, False]


def test_a_fixed_trial_takes_the_same_path(mocks, folder):
    # a rerun: no study, the report is a no-op
    assert _run(SPEC, folder, optuna.trial.FixedTrial({})) == 0.45


def test_a_collision_overflow_prunes_the_trial_and_marks_it_infeasible(mocks, folder, study):
    mocks["quantizer"].side_effect = CollisionOverflowError(OVERFLOW)

    with pytest.raises(optuna.TrialPruned) as raised:
        _run(SPEC, folder, study.ask())

    # Optuna logs the message of a pruned trial, so depth and limit stay visible
    assert str(raised.value) == OVERFLOW
    assert study.trials[0].user_attrs == {"infeasible": True}
    mocks["recommender"].assert_not_called()


def test_the_infeasible_mark_comes_from_the_error_type_not_its_message(mocks, folder, study):
    error = RuntimeError(OVERFLOW)
    mocks["quantizer"].side_effect = error

    with pytest.raises(RuntimeError) as raised:
        _run(SPEC, folder, study.ask())

    assert raised.value is error
    assert study.trials[0].user_attrs == {}


@pytest.mark.parametrize("stage", ["quantizer", "recommender"])
def test_a_crash_propagates_unchanged(mocks, folder, study, stage):
    error = RuntimeError("boom")
    mocks[stage].side_effect = error

    with pytest.raises(RuntimeError) as raised:
        _run(SPEC, folder, study.ask())

    # Optuna's catch sets FAIL, which does not count toward the budget
    assert raised.value is error
    assert study.trials[0].user_attrs == {}


def test_a_run_without_validation_records_is_an_error(mocks, folder, study):
    mocks["recommender"].side_effect = _recommender_sending([])

    with pytest.raises(ValueError) as raised:
        _run(SPEC, folder, study.ask())

    # not infeasible: Optuna's catch sets FAIL
    assert str(raised.value) == "no validation records"
    assert study.trials[0].user_attrs == {}


def test_a_run_without_a_value_is_not_tested(mocks, folder, study):
    mocks["recommender"].side_effect = _recommender_sending([])

    with pytest.raises(ValueError):
        _run(make_spec(run_test=True), folder, study.ask())

    mocks["test"].assert_not_called()


def test_semids_from_skips_the_quantizer(mocks, folder, study):
    _run(SPEC_B, folder, study.ask())

    mocks["quantizer"].assert_not_called()


def test_run_test_tests_the_best_checkpoint_once(mocks, folder, study):
    spec = make_spec(run_test=True)
    _run(spec, folder, study.ask())

    mocks["test"].assert_called_once_with(spec, folder, folder / "checkpoints" / "recommender_best.pt")


def test_without_run_test_nothing_is_tested(mocks, folder, study):
    _run(SPEC, folder, study.ask())

    mocks["test"].assert_not_called()


def test_a_used_folder_fails_before_any_stage(mocks, folder, study):
    folder.mkdir(parents=True)
    (folder / "semids.pt").write_text("an earlier trial's SIDs")

    with pytest.raises(FileExistsError) as raised:
        _run(SPEC, folder, study.ask())

    assert raised.value.filename == str(folder)
    assert (folder / "semids.pt").read_text() == "an earlier trial's SIDs"
    mocks["quantizer"].assert_not_called()
    mocks["recommender"].assert_not_called()


def test_the_runner_leaves_only_what_the_stages_write(mocks, folder, study):
    # the stages are mocked except recommender_config, which writes the resolved recommender config
    _run(SPEC, folder, study.ask())

    assert sorted(str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()) == \
        ["configs/recommender.yaml"]
