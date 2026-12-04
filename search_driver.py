"""
Hyperparameter search with Optuna: one study per dataset, phase and quantizer; the studies of a dataset share a journal.

init creates a study and its first trials, before any worker loads it; work runs its trials, one process per GPU slot.
"""
import argparse
import itertools
import os
import socket
import subprocess
from pathlib import Path

import optuna
import torch
import wandb
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.study import MaxTrialsCallback
from optuna.trial import FixedTrial, TrialState, create_trial

from search import runner, spaces, stages
from search.spec import TrialSpec

REPO = Path(__file__).resolve().parent
ROOT = REPO.parent / "search"
SEED = 42  # every search trial, so Phase B trial 0 is a Phase A trial with the seed of the others
TRIALS = {"A": 30, "B": 20}  # complete or pruned trials per study
MAX_FAILS = 3


def storage(root: str | Path, dataset: str) -> JournalStorage:
    return JournalStorage(JournalFileBackend(str(Path(root) / dataset / "journal.log")))


def trial_folder(root: str | Path, dataset: str, study_name: str, number: int) -> Path:
    return Path(root) / dataset / study_name / f"trial_{number:04d}"


def init(root: str | Path, dataset: str, phase: str, quantizer: str, a_trial: int | None = None) -> optuna.Study:
    """Create the study; Phase A enqueues its reference or grid, Phase B adds Phase A trial `a_trial` as trial 0."""
    stages.config_parts(dataset, quantizer)  # ValueError without search configs
    if (phase == "B") != (a_trial is not None):
        raise ValueError("Phase B needs a_trial, Phase A takes none")
    grid = spaces.grid(phase, quantizer)  # ValueError for another phase
    (Path(root) / dataset).mkdir(parents=True, exist_ok=True)
    if phase == "B":
        # the Phase A trial ran the reference recommender on its own SIDs with the search seed: a Phase B trial
        source = optuna.load_study(study_name=f"A-{quantizer}", storage=storage(root, dataset)).trials[a_trial]
        # by number, not position; a pruned trial carries its last report as value, so Optuna's check is not enough
        if source.number != a_trial or source.state != TrialState.COMPLETE:
            raise ValueError(f"Phase A trial {a_trial} is no complete trial")
        fixed = FixedTrial(spaces.reference(phase, quantizer))
        spaces.space(phase, quantizer)(fixed)
        # built before the study, so a failed call leaves no study behind
        first = create_trial(params=fixed.params, distributions=fixed.distributions, value=source.value)
    study = optuna.create_study(storage=storage(root, dataset), study_name=f"{phase}-{quantizer}",
                                direction="maximize")
    if phase == "A":
        points = [dict(zip(grid, point)) for point in itertools.product(*grid.values())] if grid \
            else [spaces.reference(phase, quantizer)]
        for params in points:
            study.enqueue_trial(params)
    else:
        study.set_user_attr("a_trial", a_trial)
        study.add_trial(first)
    return study


def work(root: str | Path, dataset: str, phase: str, quantizer: str) -> None:
    """Run trials until the study has its budget; an RQ-KMeans Phase A worker runs one enqueued point."""
    commit = _clean_commit()
    study = optuna.load_study(study_name=f"{phase}-{quantizer}", storage=storage(root, dataset))
    grid = spaces.grid(phase, quantizer) is not None
    # TPE would sample a fifth point from the four-point space, a duplicate; assumes one process per waiting point
    if grid and not study.get_trials(deepcopy=False, states=(TrialState.WAITING,)):
        raise ValueError(f"{study.study_name} of {dataset} has no waiting point")
    semids_from = str(trial_folder(root, dataset, f"A-{quantizer}", study.user_attrs["a_trial"])) \
        if phase == "B" else None

    def objective(trial: optuna.Trial) -> float:
        overrides = spaces.space(phase, quantizer)(trial)
        trial.set_user_attr("host", socket.gethostname())
        trial.set_user_attr("gpu", os.environ.get("CUDA_VISIBLE_DEVICES"))
        trial.set_user_attr("commit", commit)
        spec = TrialSpec(dataset=dataset, quantizer=quantizer, phase=phase,
                         quantizer_overrides=overrides.quantizer, recommender_overrides=overrides.recommender,
                         quantizer_seed=SEED, recommender_seed=SEED, semids_from=semids_from, run_test=False,
                         source={})
        return runner.run_trial(spec, trial_folder(root, dataset, study.study_name, trial.number), trial)

    study.optimize(objective, n_trials=1 if grid else None, catch=(Exception,), gc_after_trial=True,
                   callbacks=[MaxTrialsCallback(TRIALS[phase], states=(TrialState.COMPLETE, TrialState.PRUNED)),
                              StopAfterFails(MAX_FAILS), clean_up])


class StopAfterFails:
    """Stops the worker after `n` failed trials in a row (Optuna recipe "Callback for Study.optimize")."""

    def __init__(self, n: int):
        self.n, self.fails = n, 0

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        self.fails = self.fails + 1 if trial.state == TrialState.FAIL else 0
        if self.fails >= self.n:
            study.stop()


def clean_up(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
    """Frees what a trial leaves in the process; Optuna calls it after its gc.collect()."""
    if wandb.run is not None:
        wandb.finish(exit_code=1)  # a crashed stage left it open, and the next wandb.init would return it
    torch.cuda.empty_cache()  # for the other process on the card
    torch.compiler.reset()  # the next trial compiles another model


def _clean_commit() -> str:
    """
    HEAD of the repo; RuntimeError for uncommitted changes to tracked files, which the commit would not record.
    Untracked files are left out: the sync cannot delete, so modules deleted in git stay on the server unimported.
    """
    status = _git("status", "--porcelain", "--untracked-files=no")
    if status:
        raise RuntimeError(f"uncommitted changes in {REPO}:\n{status}")
    return _git("rev-parse", "HEAD").strip()


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function in [("init", init), ("work", work)]:
        command = commands.add_parser(name, help=function.__doc__)
        command.add_argument("--root", type=Path, default=ROOT)
        command.add_argument("--dataset", required=True)
        command.add_argument("--phase", choices=["A", "B"], required=True)
        command.add_argument("--quantizer", required=True)
    commands.choices["init"].add_argument("--a-trial", type=int)
    args = parser.parse_args(argv)
    if args.command == "init":
        init(args.root, args.dataset, args.phase, args.quantizer, args.a_trial)
    else:
        work(args.root, args.dataset, args.phase, args.quantizer)


if __name__ == "__main__":
    main()
