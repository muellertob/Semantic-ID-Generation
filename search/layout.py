"""
Names inside a dataset folder, in one place, so the worker, the reaper and the rerun queue agree on them.

A trial folder is named after the Optuna trial number, so a retried trial gets a folder of its own.
A rerun job is named after its source trial and seed, so queuing the same rerun twice names the same file.
"""
import re
from pathlib import Path


def trial_folder(study_dir: str | Path, number: int) -> Path:
    return Path(study_dir) / f"trial_{number:04d}"


def trial_number(folder: str | Path) -> int:
    """The trial number in a trial folder's name; ValueError for any other folder."""
    match = re.fullmatch(r"trial_(\d{4,})", Path(folder).name)
    if match is None:
        raise ValueError(f"{folder} is no trial folder (trial_<nnnn>)")
    return int(match.group(1))


def job_path(dataset_dir: str | Path, kind: str, study: str, number: int, seed: int) -> Path:
    return Path(dataset_dir) / "queue" / kind / f"{study}-t{number:04d}-s{seed}.json"
