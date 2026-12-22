"""
Hyperparameter search with Optuna: one study per dataset, phase and quantizer; the studies of a dataset share a journal.

init creates a study and its first trials, before any worker loads it; work runs its trials, one process per GPU slot.
confirm reruns a trial with another seed, final a Phase B trial on a new fit; neither is stored in a study.
The SASRec baseline (quantizer sasrec) has one phase, S, in place of A and B; its final run reruns an S trial.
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
from optuna.trial import FixedTrial, FrozenTrial, TrialState

from search import spaces, stages

REPO = Path(__file__).resolve().parent
ROOT = REPO.parent / "search_cosine"  # "search" holds the runs whose Phase B had a constant learning rate
SEED = 42  # every search trial
TRIALS = {"A": 30, "B": 20, "S": 50}  # complete or pruned trials per study; S, SASRec's, is A + B of a SID model
MAX_FAILS = 3
FINAL_EPOCHS_FACTOR = 2  # final runs train twice the search's epochs (SID models: 200k steps)


def storage(root: str | Path, dataset: str) -> JournalStorage:
    return JournalStorage(JournalFileBackend(str(Path(root) / dataset / "journal.log")))


def trial_folder(root: str | Path, dataset: str, study_name: str, number: int, seed: int = SEED) -> Path:
    """The folder of a trial, or of its rerun with another seed."""
    name = f"trial_{number:04d}" if seed == SEED else f"trial_{number:04d}_seed{seed}"
    return Path(root) / dataset / study_name / name


def init(root: str | Path, dataset: str, phase: str, quantizer: str, a_trial: int | None = None) -> optuna.Study:
    """Create the study with its start points or grid enqueued; Phase B trains on the SIDs of Phase A trial a_trial."""
    stages.config_parts(dataset, quantizer)  # ValueError without search configs
    if (phase == "B") != (a_trial is not None):
        raise ValueError("Phase B needs a_trial, Phase A and S take none")
    grid = spaces.grid(phase, quantizer)  # ValueError for another phase
    (Path(root) / dataset).mkdir(parents=True, exist_ok=True)
    if phase == "B":
        # checked before the study is created, so a failed call leaves no study behind
        _complete_trial(optuna.load_study(study_name=f"A-{quantizer}", storage=storage(root, dataset)), a_trial)
    study = optuna.create_study(storage=storage(root, dataset), study_name=f"{phase}-{quantizer}",
                                direction="maximize")
    if phase == "B":
        study.set_user_attr("a_trial", a_trial)
    points = [dict(zip(grid, point)) for point in itertools.product(*grid.values())] if grid \
        else spaces.start_points(phase, quantizer)
    for params in points:
        study.enqueue_trial(params)
    return study


def work(root: str | Path, dataset: str, phase: str, quantizer: str, trials: int | None = None) -> None:
    """
    Run trials until the study has its budget, at most `trials` of them, failed ones included; an RQ-KMeans Phase A
    worker runs one enqueued point.
    """
    commit = _clean_commit()
    study = optuna.load_study(study_name=f"{phase}-{quantizer}", storage=storage(root, dataset))
    counted = (TrialState.COMPLETE, TrialState.PRUNED)
    # MaxTrialsCallback only looks after a trial: a worker started on a full study would run one more
    if len(study.get_trials(deepcopy=False, states=counted)) >= TRIALS[phase]:
        raise ValueError(f"{study.study_name} of {dataset} already has its {TRIALS[phase]} trials")
    grid = spaces.grid(phase, quantizer) is not None
    # TPE would sample a fifth point from the four-point space, a duplicate; assumes one process per waiting point
    if grid and not study.get_trials(deepcopy=False, states=(TrialState.WAITING,)):
        raise ValueError(f"{study.study_name} of {dataset} has no waiting point")
    semids_from = _semids_from(root, dataset, phase, quantizer, study, SEED)

    def objective(trial: optuna.Trial) -> float:
        overrides = spaces.space(phase, quantizer)(trial)
        trial.set_user_attr("host", socket.gethostname())
        trial.set_user_attr("gpu", os.environ.get("CUDA_VISIBLE_DEVICES"))
        trial.set_user_attr("commit", commit)
        spec = stages.TrialSpec(dataset=dataset, quantizer=quantizer, phase=phase,
                                quantizer_overrides=overrides.quantizer, recommender_overrides=overrides.recommender,
                                seed=SEED, semids_from=semids_from, run_test=False)
        return stages.run_trial(spec, trial_folder(root, dataset, study.study_name, trial.number), trial)

    study.optimize(objective, n_trials=1 if grid else trials, catch=(Exception,), gc_after_trial=True,
                   callbacks=[MaxTrialsCallback(TRIALS[phase], states=counted),
                              StopAfterFails(MAX_FAILS), clean_up])


def confirm(root: str | Path, dataset: str, phase: str, quantizer: str, number: int, seed: int) -> float:
    """Rerun trial `number` with `seed`; Phase B on the SIDs of its Phase A trial's run with that seed."""
    _clean_commit()
    study = optuna.load_study(study_name=f"{phase}-{quantizer}", storage=storage(root, dataset))
    fixed = FixedTrial(_complete_trial(study, number).params)
    overrides = spaces.space(phase, quantizer)(fixed)
    semids_from = _semids_from(root, dataset, phase, quantizer, study, seed)
    # checked before run_trial creates the folder, which would block the retry once the SIDs exist
    if semids_from is not None and not Path(semids_from, "semids.pt").is_file():
        raise FileNotFoundError(f"no SIDs in {semids_from}: confirm the Phase A trial with seed {seed} first")
    spec = stages.TrialSpec(dataset=dataset, quantizer=quantizer, phase="confirm",
                            quantizer_overrides=overrides.quantizer, recommender_overrides=overrides.recommender,
                            seed=seed, semids_from=semids_from, run_test=False)
    return stages.run_trial(spec, trial_folder(root, dataset, study.study_name, number, seed), fixed)


def final(root: str | Path, dataset: str, quantizer: str, number: int, seed: int) -> float:
    """Final run with `seed`: Phase B trial `number` on a new fit of its Phase A trial (SASRec: S trial), 2 x epochs, tested."""
    _clean_commit()
    if quantizer == spaces.SASREC_NAME:
        return _final_sasrec(root, dataset, number, seed)
    b_study = optuna.load_study(study_name=f"B-{quantizer}", storage=storage(root, dataset))
    a_study = optuna.load_study(study_name=f"A-{quantizer}", storage=storage(root, dataset))
    # one FixedTrial per space: both name their learning rate "lr", and a FixedTrial returns a name's first value
    a_fixed = FixedTrial(_complete_trial(a_study, b_study.user_attrs["a_trial"]).params)
    b_fixed = FixedTrial(_complete_trial(b_study, number).params)
    recommender = {**spaces.space("B", quantizer)(b_fixed).recommender,
                   "seq2seq.num_epochs": FINAL_EPOCHS_FACTOR * stages.search_epochs(dataset)}
    spec = stages.TrialSpec(dataset=dataset, quantizer=quantizer, phase="final",
                            quantizer_overrides=spaces.space("A", quantizer)(a_fixed).quantizer,
                            recommender_overrides=recommender, seed=seed, semids_from=None, run_test=True)
    return stages.run_trial(spec, _final_folder(root, dataset, quantizer, number, seed), b_fixed)


def _final_sasrec(root: str | Path, dataset: str, number: int, seed: int) -> float:
    """The SASRec final: phase S trial `number` with `seed`, twice the search's epochs, tested."""
    study = optuna.load_study(study_name=f"S-{spaces.SASREC_NAME}", storage=storage(root, dataset))
    fixed = FixedTrial(_complete_trial(study, number).params)
    recommender = {**spaces.space("S", spaces.SASREC_NAME)(fixed).recommender,
                   "sasrec.num_epochs": FINAL_EPOCHS_FACTOR * stages.search_epochs(dataset)}
    spec = stages.TrialSpec(dataset=dataset, quantizer=spaces.SASREC_NAME, phase="final", quantizer_overrides={},
                            recommender_overrides=recommender, seed=seed, semids_from=None, run_test=True)
    return stages.run_trial(spec, _final_folder(root, dataset, spaces.SASREC_NAME, number, seed), fixed)


def _final_folder(root: str | Path, dataset: str, quantizer: str, number: int, seed: int) -> Path:
    # every final seed in the name, the search seed too
    return Path(root) / dataset / f"final-{quantizer}" / f"trial_{number:04d}_seed{seed}"


def _complete_trial(study: optuna.Study, number: int) -> FrozenTrial:
    """Trial `number` of `study`; ValueError unless it is complete (a pruned trial carries its last report as value)."""
    trial = study.trials[number]
    if trial.number != number or trial.state != TrialState.COMPLETE:  # by number: trials[-1] is the last trial
        raise ValueError(f"{study.study_name} trial {number} is no complete trial")
    return trial


def _semids_from(root: str | Path, dataset: str, phase: str, quantizer: str, study: optuna.Study,
                 seed: int) -> str | None:
    """Phase B trains on the SIDs of its Phase A trial's run with `seed`; Phase A fits its own, S needs none."""
    if phase != "B":
        return None
    return str(trial_folder(root, dataset, f"A-{quantizer}", study.user_attrs["a_trial"], seed))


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
    for function in (init, work, confirm, final):
        command = commands.add_parser(function.__name__, help=function.__doc__)
        command.set_defaults(function=function)
        command.add_argument("--root", type=Path, default=ROOT)
        command.add_argument("--dataset", required=True)
        if function is not final:
            command.add_argument("--phase", choices=["A", "B", "S"], required=True)
        command.add_argument("--quantizer", required=True)
    commands.choices["init"].add_argument("--a-trial", type=int)
    commands.choices["work"].add_argument("--trials", type=int)
    for name in ("confirm", "final"):
        commands.choices[name].add_argument("--trial", dest="number", type=int, required=True)
        commands.choices[name].add_argument("--seed", type=int, required=True)
    args = vars(parser.parse_args(argv))
    del args["command"]
    args.pop("function")(**args)


if __name__ == "__main__":
    main()
