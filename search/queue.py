"""
The rerun queue, writing side: confirmation and final runs of complete search trials, as job files for the workers.

A job is one source trial with one seed, in <dataset>/queue/<kind>/. Its spec is the source trial's spec with new seeds:
- confirm of a Phase A trial: quantizer and recommender run again;
- confirm of a Phase B trial: only the recommender runs again, on the same SIDs;
- final: quantizer and recommender run again, plus the test set; a Phase B trial takes the quantizer config of the
  Phase A trial whose SIDs it used.
Which trials are queued is the caller's choice; the winner rule lives outside this code.
"""
import dataclasses
import json
from pathlib import Path

from search.json_files import create_json
from search.layout import job_path, trial_number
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


def _same_job(path: Path, job: dict) -> None:
    if json.loads(path.read_text()) != job:
        raise ValueError(f"{path} exists with other content; remove it first if the request really changed")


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
