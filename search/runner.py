"""
One search trial or rerun (a FixedTrial) in its own folder.

A collision overflow prunes the trial and marks it infeasible; any other exception propagates to Optuna.
"""
from pathlib import Path

import optuna
from omegaconf import OmegaConf

import train_seq2seq
from generate_semids import CollisionOverflowError
from search import stages
from search.spec import TrialSpec

INFEASIBLE_ATTR = "infeasible"


def run_trial(spec: TrialSpec, folder: str | Path, trial: optuna.Trial | optuna.trial.FixedTrial, *,
              compile: bool) -> float:
    """Run the stages of `spec` in a new `folder` and return the best validation value."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    try:
        return _run_stages(spec, folder, trial, compile)
    except CollisionOverflowError as error:
        trial.set_user_attr(INFEASIBLE_ATTR, True)
        raise optuna.TrialPruned(str(error)) from error


def _run_stages(spec: TrialSpec, folder: Path, trial, compile: bool) -> float:
    if spec.semids_from is None:
        stages.quantizer(spec, folder, compile)
    config = stages.recommender_config(spec, folder, compile)
    name, k = train_seq2seq.get_checkpoint_metric(OmegaConf.load(config))
    metric = f"{name}@{k}"
    best = []  # the trainer's best checkpoint value after each validation

    def on_validation(record: dict) -> bool:
        trial.report(record[metric], record["global_step"])
        best.append(record[f"best_{metric}"])
        return False  # never stops the run

    result = stages.recommender(spec, folder, config, on_validation)
    if not best:
        raise ValueError("no validation records")
    if spec.run_test:
        stages.test(spec, folder, result.best_checkpoint)
    return best[-1]
