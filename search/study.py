"""
The Optuna studies of the search: one per dataset, phase and quantizer, each with its journal in its own folder.

Every study maximizes validation NDCG@10, never prunes and samples with TPE. Phase A of RQ-KMeans enqueues its grid at
init and has no slot beyond its waiting points. The journal stores neither sampler nor pruner, so every load builds them
again.

The budget counts complete, pruned, infeasible and live running trials; a crash or a dead worker is retried, so its
trial does not count. Init sets the budget only after it has enqueued the first trials; until then the study has no
slot, so no worker asks before them.
"""
import itertools
from datetime import datetime
from pathlib import Path

import optuna
from optuna.pruners import NopPruner
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import TrialState

from search.json_files import read_json
from search.layout import JOURNAL, study_dir, study_name, trial_folder
from search.reaper import is_stale
from search.spec import TrialSpec


def open_storage(folder: str | Path) -> JournalStorage:
    # writers lock the journal by creating a lock file with O_EXCL, which NFS v3 and later do atomically
    path = str(Path(folder) / JOURNAL)
    return JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path)))


def make_sampler() -> TPESampler:
    # the protocol's TPE settings, written out although they are Optuna 5.1's defaults; seed None: the docs advise no
    # seed or distinct seeds per process in distributed runs
    return TPESampler(n_startup_trials=10, constant_liar=True, multivariate=True, seed=None)


def init_study(root: str | Path, dataset: str, phase: str, quantizer: str, budget: int, *,
               reference: dict | None = None, grid: dict[str, list] | None = None,
               semids_from: str | Path | None = None) -> optuna.Study:
    """
    Create the study (ValueError if it exists) with its budget; Phase B records the Phase A trial whose SIDs it uses,
    a complete trial of the same dataset and quantizer with its semids.pt.
    Phase A of RQ-KMeans enqueues all points of its grid; any other study enqueues the reference, if given.
    """
    if phase not in ("A", "B"):
        raise ValueError(f"phase must be A or B, got {phase!r}")
    if type(budget) is not int or budget < 1:
        raise ValueError(f"the budget must be a positive int, got {budget!r}")
    if (phase == "B") != (semids_from is not None):
        raise ValueError("a Phase B study needs semids_from, a Phase A study fits its own quantizer")
    if (phase, quantizer) == ("A", "rqkmeans"):
        if grid is None or reference is not None:
            raise ValueError("Phase A of rqkmeans runs exactly its grid: give the grid and no reference "
                             "(the reference is one of its points)")
        first = [dict(zip(grid, point)) for point in itertools.product(*grid.values())]
        if budget != len(first):
            raise ValueError(f"a grid study runs each of its {len(first)} points once, not {budget} trials")
    elif grid is not None:
        raise ValueError(f"Phase {phase} of {quantizer} samples with TPE: it takes no grid")
    else:
        first = [reference] if reference is not None else []
    if semids_from is not None:
        _check_sid_source(Path(semids_from), dataset, quantizer)
    folder = study_dir(root, dataset, phase, quantizer)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        study = optuna.create_study(storage=open_storage(folder), study_name=study_name(dataset, phase, quantizer),
                                    sampler=make_sampler(), pruner=NopPruner(), direction="maximize",
                                    load_if_exists=False)
    except optuna.exceptions.DuplicatedStudyError:
        raise ValueError(f"{folder} holds this study already") from None
    if semids_from is not None:
        study.set_user_attr("semids_from", str(Path(semids_from).absolute()))  # read by workers on other hosts
    if grid is not None:
        study.set_user_attr("grid_points", len(first))
    for params in first:
        study.enqueue_trial(params)
    study.set_user_attr("budget", budget)
    return study


def _check_sid_source(folder: Path, dataset: str, quantizer: str) -> None:
    # SIDs of another quantizer, dataset or a rerun would be trained on without an error, and an unfinished trial was
    # never a candidate; without semids.pt every trial of the study would fail, each only after its retries
    trial = read_json(folder / "trial.json")
    if trial is None:
        raise ValueError(f"semids_from {folder} is no trial folder: it holds no trial.json")
    spec = TrialSpec.from_json(trial["spec"])
    if (spec.phase, spec.semids_from, spec.dataset, spec.quantizer) != ("A", None, dataset, quantizer):
        raise ValueError(f"semids_from {folder} is no Phase A trial of {dataset} / {quantizer}")
    outcome = trial.get("outcome")
    if outcome is None or outcome["status"] != "complete":
        raise ValueError(f"semids_from {folder} is no complete trial: its outcome is "
                         f"{outcome['status'] if outcome else 'not written'}")
    if not (folder / "semids.pt").exists():
        raise ValueError(f"semids_from {folder} holds no semids.pt")


def load_study(root: str | Path, dataset: str, phase: str, quantizer: str) -> optuna.Study:
    return optuna.load_study(study_name=study_name(dataset, phase, quantizer),
                             storage=open_storage(study_dir(root, dataset, phase, quantizer)),
                             sampler=make_sampler(), pruner=NopPruner())


def slots_left(study: optuna.Study, root: str | Path, now: datetime) -> int:
    """The budget (study user attr) minus the trials that count toward it; negative after an overshoot."""
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")  # heartbeats are UTC with an offset
    folder = Path(root) / study.study_name  # the study name is its folder relative to the search root
    attrs = study.user_attrs
    budget = attrs.get("budget")
    if budget is None:
        return 0  # init has not finished enqueuing
    trials = study.get_trials(deepcopy=False)
    used = 0
    for trial in trials:
        if trial.state in (TrialState.COMPLETE, TrialState.PRUNED):
            used += 1
        elif trial.state == TrialState.FAIL and trial.user_attrs.get("failure") == "infeasible":
            used += 1  # a deterministic failure: a retry would fail again, so it counts as a tried config
        elif trial.state == TrialState.RUNNING and not is_stale(trial_folder(folder, trial.number), trial, now):
            used += 1
    if "grid_points" in attrs:
        # a crash with no retry left frees a slot, but a trial beyond the enqueued points would repeat one
        return min(budget - used, sum(trial.state == TrialState.WAITING for trial in trials))
    return budget - used
