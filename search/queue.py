"""
The rerun queue: confirm and final runs of complete search trials, as job files for the workers.

A job is one source trial with one seed, in <dataset>/queue/<kind>/; its spec is the source's with new seeds.
A confirm reruns what the trial trained (Phase B: only the recommender, on the same SIDs); a final reruns quantizer
and recommender plus the test set, a Phase B trial with the quantizer config of its Phase A trial.
Which trials to queue is the caller's choice.

Attempts are files next to the job, created exclusively and never removed: <job>.claim-<n> takes attempt n,
<job>.release-<n> frees it after a crash or a dead worker. A release names its attempt, so it never frees a later one.
"""
import dataclasses
import json
import os
import socket
from datetime import datetime
from pathlib import Path

from search.json_files import create_json, read_json
from search.layout import job_path, queue_dir, rerun_folder, trial_number
from search.reaper import GRACE, MAX_RETRIES
from search.spec import TrialSpec

KINDS = ("final", "confirm")  # in the order workers take them


def confirm_spec(source: str | Path, seed: int, run_test: bool) -> TrialSpec:
    source = Path(source).absolute()  # "from" is read by workers on other hosts, in other folders
    spec = _candidate(source)
    quantizer_seed = seed if spec.semids_from is None else spec.quantizer_seed
    return dataclasses.replace(spec, phase="confirm", quantizer_seed=quantizer_seed, recommender_seed=seed,
                               run_test=run_test, source={"from": str(source)})


def final_spec(source: str | Path, seed: int) -> TrialSpec:
    source = Path(source).absolute()
    spec = _candidate(source)
    quantizer_overrides, origin = spec.quantizer_overrides, {"from": str(source)}
    if spec.semids_from is not None:
        quantizer_overrides = _quantizer_trial(spec).quantizer_overrides
        origin["quantizer_from"] = spec.semids_from
    return dataclasses.replace(spec, phase="final", quantizer_overrides=quantizer_overrides, semids_from=None,
                               quantizer_seed=seed, recommender_seed=seed, run_test=True, source=origin)


def queue_reruns(source: str | Path, kind: str, seeds: list[int], *, run_test: bool = False,
                 require_gpu: str | None = None) -> list[Path]:
    """
    Write one job per seed; returns the jobs this call created. A job that exists with the same content is skipped;
    one with other content raises ValueError before any job is written. A final run always runs the test set.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {list(KINDS)}, got {kind!r}")
    if not seeds:
        raise ValueError("no seeds given")
    source = Path(source).absolute()  # a relative "trial_0007" has no study folder in its text
    jobs = []
    for seed in seeds:
        spec = final_spec(source, seed) if kind == "final" else confirm_spec(source, seed, run_test)
        path = job_path(source.parent.parent, kind, source.parent.name, trial_number(source), seed)
        jobs.append((path, {"spec": spec.to_json(), "require_gpu": require_gpu}))
    for path, job in jobs:
        if path.exists():
            _same_job(path, job)
        elif _claim(path, 0).exists():  # deleted by hand, but its attempts remain: a new job would inherit them
            raise ValueError(f"{path} was deleted after a worker took it: delete its .claim-*/.release-* files and "
                             f"its run folders ({rerun_folder(path, 0)}, -retry*) before queuing it again")
    created = []
    for path, job in jobs:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            create_json(path, job)
        except FileExistsError:
            _same_job(path, job)  # another caller may have queued it since the check above
            continue
        created.append(path)
    return created


@dataclasses.dataclass(frozen=True)
class Claimed:
    job: Path
    attempt: int
    spec: TrialSpec
    folder: Path  # where this attempt runs


def claim_next(dataset_dir: str | Path, gpu_name: str | None, now: datetime) -> Claimed | None:
    """Take the next job this worker may run: final before confirm, oldest first; None if there is none."""
    _check_aware(now)
    for kind in KINDS:  # final before confirm
        for job in list_jobs(dataset_dir, kind):
            attempt = _open_attempt(job)
            if attempt is None:
                continue
            spec, require_gpu = read_job(job)
            if require_gpu not in (None, gpu_name):
                continue
            try:
                create_json(_claim(job, attempt), _stamp(now))
            except FileExistsError:
                continue  # another worker was faster
            return Claimed(job, attempt, spec, rerun_folder(job, attempt))
    return None


def release(dataset_dir: str | Path, now: datetime) -> list[Path]:
    """Release every stale attempt (see job_status); returns the release files this call created."""
    _check_aware(now)
    released = []
    for job in [job for kind in KINDS for job in list_jobs(dataset_dir, kind)]:
        status = job_status(job, now)
        if status.state != "stale":
            continue
        attempt = status.attempts - 1
        try:
            create_json(_release(job, attempt), _stamp(now))
        except FileExistsError:
            continue  # another releaser was faster
        released.append(_release(job, attempt))
    return released


@dataclasses.dataclass(frozen=True)
class JobStatus:
    state: str
    attempts: int  # taken so far, released or not
    trial: dict | None  # the last attempt's trial.json, also after its release; None while not written


def job_status(job: str | Path, now: datetime) -> JobStatus:
    """
    A job's state, by its last attempt: "queued": an attempt can be taken; "running": taken, and its worker shows life;
    "stale": taken, but crashed or its worker died, with a retry left (release() frees it); "done": complete;
    "failed": infeasible, or no retry left. Every file is read once, so state and trial describe the same attempt.
    """
    _check_aware(now)
    job = Path(job)
    attempts = 0
    while _claim(job, attempts).exists():
        attempts += 1
    if attempts == 0:
        return JobStatus("queued", 0, None)
    attempt = attempts - 1
    folder = rerun_folder(job, attempt)
    trial = read_json(folder / "trial.json")
    if _release(job, attempt).exists():
        return JobStatus("queued", attempts, trial)
    outcome = trial.get("outcome") if trial else None
    if outcome is not None and outcome["status"] == "complete":
        state = "done"
    elif outcome is not None and outcome["failure_class"] == "infeasible":
        state = "failed"
    elif outcome is None and _alive(folder, _claim(job, attempt), now):
        state = "running"
    else:
        state = "stale" if attempt < MAX_RETRIES else "failed"
    return JobStatus(state, attempts, trial)


def _open_attempt(job: Path) -> int | None:
    """The attempt that can be taken now, or None while the last one taken is not released."""
    attempt = 0
    while _claim(job, attempt).exists():
        if not _release(job, attempt).exists():
            return None
        attempt += 1
    return attempt


def _alive(folder: Path, claim: Path, now: datetime) -> bool:
    """The heartbeat is younger than GRACE; before the first beat, the claim is."""
    heartbeat = folder / "heartbeat"
    last_sign = _time_in(heartbeat if heartbeat.exists() else claim)
    return now - last_sign <= GRACE


def list_jobs(dataset_dir: str | Path, kind: str) -> list[Path]:
    """The jobs of `kind`, oldest first; the name breaks ties, so every worker sees the same order."""
    found = []
    for job in queue_dir(dataset_dir, kind).glob("*.json"):
        try:
            found.append((job.stat().st_mtime, job.name, job))
        except FileNotFoundError:
            continue  # removed by hand since the listing
    return [job for _, _, job in sorted(found)]


def read_job(job: str | Path) -> tuple[TrialSpec, str | None]:
    """The spec of a job and the card it requires (None: any card)."""
    data = json.loads(Path(job).read_text())
    return TrialSpec.from_json(data["spec"]), data["require_gpu"]


def _claim(job: Path, attempt: int) -> Path:
    return job.with_suffix(f".claim-{attempt}")


def _release(job: Path, attempt: int) -> Path:
    return job.with_suffix(f".release-{attempt}")


def _check_aware(now: datetime) -> None:
    # claim times and heartbeats are UTC with an offset; a naive time cannot be compared with them
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")


def _stamp(now: datetime) -> dict:
    return {"host": socket.gethostname(), "pid": os.getpid(), "time": now.isoformat(timespec="seconds")}


def _time_in(path: Path) -> datetime:
    return datetime.fromisoformat(json.loads(path.read_text())["time"])


def _same_job(path: Path, job: dict) -> None:
    if json.loads(path.read_text()) != job:
        raise ValueError(f"{path} exists with other content: delete it first if the request really changed "
                         "(once taken, also its .claim-*/.release-* files and run folders)")


def _candidate(source: str | Path) -> TrialSpec:
    """The spec of a complete search trial; ValueError for a rerun or a trial that did not complete."""
    data = _trial_json(source)
    spec = TrialSpec.from_json(data["spec"])
    if spec.phase not in ("A", "B"):
        raise ValueError(f"{source} is a {spec.phase} run: reruns are made from search trials only")
    status = data.get("outcome", {}).get("status")
    if status != "complete":
        raise ValueError(f"{source} is no candidate: its outcome is {status or 'not written yet'}")
    return spec


def _quantizer_trial(spec: TrialSpec) -> TrialSpec:
    """The Phase A trial whose SIDs a Phase B trial used."""
    quantizer_spec = TrialSpec.from_json(_trial_json(spec.semids_from)["spec"])
    if (quantizer_spec.phase, quantizer_spec.semids_from) != ("A", None) or \
            (quantizer_spec.dataset, quantizer_spec.quantizer) != (spec.dataset, spec.quantizer):
        raise ValueError(f"{spec.semids_from} is no Phase A trial of {spec.dataset} / {spec.quantizer}: "
                         "its quantizer config cannot be taken over")
    return quantizer_spec


def _trial_json(folder: str | Path) -> dict:
    return json.loads((Path(folder) / "trial.json").read_text())
