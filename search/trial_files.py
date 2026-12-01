"""
What a run leaves in its folder for other processes: trial.json with its outcome, and the failure class Optuna sees.

The runner writes trial.json; the study, the reaper, the rerun queue and the export read it. Its names, values and
readers live here, so all of them agree on what a run left behind. The module imports neither torch nor W&B, so
the readers do not load the training code.
"""
import dataclasses
from pathlib import Path

from search.json_files import read_json
from search.layout import TRIAL_JSON
from search.spec import TrialSpec

COMPLETE, FAILED = "complete", "failed"  # the outcome's status
INFEASIBLE, REAPED, CRASH = "infeasible", "reaped", "crash"  # its failure class
FAILURE_ATTR = "failure"  # Optuna user attr: the failure class of a FAIL a worker told; a reaper's FAIL has none


@dataclasses.dataclass(frozen=True)
class TrialOutcome:
    status: str                # COMPLETE | FAILED
    value: float | None        # the objective value; None unless complete
    failure_class: str | None  # None | INFEASIBLE | REAPED | CRASH
    error: str | None          # "<exception type>: <message>", or None
    timings: dict              # quantizer_seconds, recommender_seconds, test_seconds; None for a stage that did
                               # not finish


def read_trial(folder: str | Path) -> dict | None:
    """The trial.json of `folder`, or None while it is not written."""
    return read_json(Path(folder) / TRIAL_JSON)


def existing_trial(folder: str | Path) -> dict:
    """The trial.json of `folder`; ValueError if there is none."""
    trial = read_trial(folder)
    if trial is None:
        raise ValueError(f"{folder} is no trial folder: it holds no {TRIAL_JSON}")
    return trial


def outcome_of(trial: dict | None) -> dict | None:
    """The outcome of a trial.json, or None while the run has not ended (or trial.json is not written)."""
    return trial.get("outcome") if trial else None


def sid_source(folder: str | Path, dataset: str, quantizer: str) -> TrialSpec:
    """
    The spec of the Phase A trial in `folder` whose SIDs a Phase B run of `dataset` / `quantizer` trains on;
    ValueError unless it is a complete Phase A trial of the same dataset and quantizer with its semids.pt.
    """
    # SIDs of another quantizer, dataset or a rerun would be trained on without an error, and an unfinished trial was
    # never a candidate; without semids.pt every run on them would fail, each only after its retries
    folder = Path(folder)
    try:
        trial = existing_trial(folder)
    except ValueError as error:
        raise ValueError(f"semids_from {error}") from None  # says which folder: the run's, or its SID source
    spec = TrialSpec.from_json(trial["spec"])
    if (spec.phase, spec.semids_from, spec.dataset, spec.quantizer) != ("A", None, dataset, quantizer):
        raise ValueError(f"semids_from {folder} is no Phase A trial of {dataset} / {quantizer}")
    outcome = outcome_of(trial)
    if outcome is None or outcome["status"] != COMPLETE:
        raise ValueError(f"semids_from {folder} is no complete trial: its outcome is "
                         f"{outcome['status'] if outcome else 'not written'}")
    if not (folder / "semids.pt").exists():
        raise ValueError(f"semids_from {folder} holds no semids.pt")
    return spec
