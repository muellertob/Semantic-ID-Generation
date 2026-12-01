"""
Names inside the search root, in one place, so the worker, the reaper and the rerun queue agree on them.

Every run writes into a folder of its own: a trial folder is named after the Optuna trial number, a rerun folder
after kind, source trial, seed and, from the first retry on, the attempt.
A rerun job is named after source trial and seed, so queuing the same rerun twice names the same file.
"""
import re
from pathlib import Path


JOURNAL = "journal.log"  # the Optuna journal of a study, in its study folder
TRIAL_JSON = "trial.json"  # what a run folder ran and, once it ended, its outcome
HEARTBEAT = "heartbeat"  # in a run folder, rewritten while the run lives
REAP_MARK = "reaped"  # in a trial folder, created by the one reaper that ends the trial


def study_name(dataset: str, phase: str, quantizer: str) -> str:
    """The Optuna study name: the study folder relative to the search root, e.g. toys/A-rqvae."""
    return f"{dataset}/{phase}-{quantizer}"


def study_dir(root: str | Path, dataset: str, phase: str, quantizer: str) -> Path:
    return Path(root) / study_name(dataset, phase, quantizer)


def study_parts(study_dir: str | Path) -> tuple[str, str, str]:
    """(dataset, phase, quantizer) of a study folder <dataset>/<phase>-<quantizer>; ValueError for any other folder."""
    study_dir = Path(study_dir)
    match = re.fullmatch(r"([^-]+)-([^-]+)", study_dir.name)
    if match is None:
        raise ValueError(f"{study_dir} is no study folder (<phase>-<quantizer>)")
    return study_dir.parent.name, match.group(1), match.group(2)


def trial_folder(study_dir: str | Path, number: int) -> Path:
    return Path(study_dir) / f"trial_{number:04d}"


def trial_number(folder: str | Path) -> int:
    """The trial number in a trial folder's name; ValueError for any other folder."""
    match = re.fullmatch(r"trial_(\d{4,})", Path(folder).name)
    if match is None:
        raise ValueError(f"{folder} is no trial folder (trial_<nnnn>)")
    return int(match.group(1))


def queue_dir(dataset_dir: str | Path, kind: str) -> Path:
    return Path(dataset_dir) / "queue" / kind


def job_path(dataset_dir: str | Path, kind: str, study: str, number: int, seed: int) -> Path:
    return queue_dir(dataset_dir, kind) / f"{study}-t{number:04d}-s{seed}.json"


def rerun_folder(job: str | Path, attempt: int) -> Path:
    """<dataset>/rerun/<kind>/<study>-t<nnnn>/seed_<s> for the first attempt, then seed_<s>-retry<n>."""
    job = Path(job)
    match = re.fullmatch(r"(.+-t\d{4,})-s(\d+)\.json", job.name)
    if match is None:
        raise ValueError(f"{job} is no rerun job (<study>-t<nnnn>-s<seed>.json)")
    candidate, seed = match.groups()
    name = f"seed_{seed}" if attempt == 0 else f"seed_{seed}-retry{attempt}"
    return job.parent.parent.parent / "rerun" / job.parent.name / candidate / name


def claim_path(job: str | Path, attempt: int) -> Path:
    """<job without .json>.claim-<n>: taking attempt n of a rerun job."""
    return Path(job).with_suffix(f".claim-{attempt}")


def release_path(job: str | Path, attempt: int) -> Path:
    """<job without .json>.release-<n>: freeing attempt n after a crash or a dead worker."""
    return Path(job).with_suffix(f".release-{attempt}")
