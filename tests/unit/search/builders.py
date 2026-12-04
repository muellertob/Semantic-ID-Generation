"""
Run files for the search tests, built as the code writes them: a trial spec, an outcome, trial.json and a heartbeat.

Tests of the modules that read these files (study, reaper, queue, export) cannot run a real trial, so they write the
files themselves. Building them here, from the writers' own functions, keeps every test on the real format;
test_builders.py checks the builders against the runner and the heartbeat.
"""
import dataclasses
from datetime import datetime
from pathlib import Path

from search.card import CardInfo, run_context
from search.heartbeat import stamp
from search.json_files import create_json, replace_json
from search.layout import TRIAL_JSON
from search.spec import TrialSpec
from search.trial_files import COMPLETE, TrialOutcome

# the base spec: trial 0 of the Phase A study of toys / rqvae, with no overrides
BASE_SPEC = TrialSpec(dataset="toys", quantizer="rqvae", phase="A", quantizer_overrides={}, recommender_overrides={},
                      quantizer_seed=42, recommender_seed=42, semids_from=None, run_test=False,
                      source={"study": "toys/A-rqvae", "trial_number": 0, "retry_of": None})

GPU = "NVIDIA GeForce RTX 3090"
# a fast compiled card on clean code, as run_context records it on this machine
CONTEXT = run_context(CardInfo(GPU, "GPU-1", (8, 6)), True, {"git_commit": "abc123", "git_status": []})


def make_spec(**changes) -> TrialSpec:
    """BASE_SPEC with `changes`; TypeError for a field TrialSpec does not have."""
    # a copy through JSON, so no spec shares the base's dicts: a test that edits its overrides changes only its own
    return dataclasses.replace(TrialSpec.from_json(BASE_SPEC.to_json()), **changes)


def make_outcome(status: str = COMPLETE, value: float | None = 0.05, failure_class: str | None = None,
                 error: str | None = None, **timings) -> dict:
    """An outcome as the runner writes it into trial.json; timings default to 10 s, 20 s and no test."""
    timings = {"quantizer_seconds": 10, "recommender_seconds": 20, "test_seconds": None, **timings}
    return dataclasses.asdict(TrialOutcome(status, value, failure_class, error, timings))


def write_trial(folder: str | Path, spec: TrialSpec, outcome: dict | None = None, *, context: dict = CONTEXT,
                semids: bool = False) -> Path:
    """
    `folder` with trial.json as the runner leaves it: spec and context, and `outcome` once the run ended (None: still
    running). `semids` adds an empty semids.pt, the SIDs a Phase A trial fitted.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)  # as the runner: a beat may have made the folder first
    trial = {"spec": spec.to_json(), "context": context}
    if outcome is not None:
        trial["outcome"] = outcome
    create_json(folder / TRIAL_JSON, trial)
    if semids:
        (folder / "semids.pt").touch()
    return folder


def write_beat(path: str | Path, time: datetime) -> None:
    """
    The stamp of this process at `time` in `path`: a heartbeat, a queue claim or release, or a reaper mark. It
    replaces an earlier file, as the heartbeat does; claims, releases and marks are created once by the code, so a
    test writes each of them once.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_json(path, stamp(time))
