"""
The trial and rerun tables of a search root, for the winner rule and the analysis.

Trial table: one row per Optuna trial of every study, in every state. The journal's columns come as
Study.trials_dataframe exports them (params_<name>, user_attrs_<name>); the trial folder adds outcome, timings,
card and code state. The value is Optuna's: a complete trial whose folder disagrees is refused, since its row
would mix two runs.
Rerun table: one row per rerun job, with its state in the queue and its last attempt's folder.
"""
from datetime import datetime
from pathlib import Path

import optuna
import pandas as pd

from search.layout import JOURNAL, REAP_MARK, study_name, study_parts, trial_folder, trial_number
from search.queue import KINDS, job_status, list_jobs, read_job
from search.study import open_storage
from search.trial_files import COMPLETE, outcome_of, read_trial

JOURNAL_ATTRS = ("number", "value", "datetime_start", "datetime_complete", "params", "user_attrs", "state")
FOLDER_COLUMNS = ["outcome_status", "failure_class", "error", "quantizer_seconds", "recommender_seconds",
                  "test_seconds", "host", "gpu_name", "compile", "git_commit", "git_clean"]
TRIAL_COLUMNS = ["dataset", "study", "phase", "quantizer", "number", "state", "value", "datetime_start",
                 "datetime_complete"]
RERUN_COLUMNS = ["dataset", "kind", "source_study", "source_number", "seed", "require_gpu", "state", "attempts",
                 "value", *FOLDER_COLUMNS]


def trial_table(root: str | Path) -> pd.DataFrame:
    """Every trial of every study <root>/<dataset>/<phase>-<quantizer>/, sorted by dataset, study and number."""
    rows, attr_types = [], {}
    for journal in sorted(_search_root(root).glob(f"*/*/{JOURNAL}")):
        rows += _study_rows(journal.parent, attr_types)
    table = pd.DataFrame(rows)
    optuna_attrs = sorted(column for column in table.columns if column.startswith(("params_", "user_attrs_")))
    # pandas turns an int column with empty rows into floats; a trial number in retry_of must stay an int
    whole = {column: "Int64" for column in optuna_attrs if attr_types[column] == {int}}
    return table.reindex(columns=[*TRIAL_COLUMNS, *optuna_attrs, *FOLDER_COLUMNS, "reaped"]).astype(whole)


def rerun_table(root: str | Path, now: datetime) -> pd.DataFrame:
    """Every job in <root>/<dataset>/queue/<kind>/, sorted by dataset, kind, source trial and seed."""
    rows = []
    for dataset_dir in _folders(_search_root(root)):
        for kind in KINDS:
            rows += [_job_row(job, dataset_dir.name, kind, now) for job in list_jobs(dataset_dir, kind)]
    rows.sort(key=lambda row: (row["dataset"], row["kind"], row["source_study"], row["source_number"], row["seed"]))
    return pd.DataFrame(rows, columns=RERUN_COLUMNS)


def _job_row(job: Path, dataset: str, kind: str, now: datetime) -> dict:
    spec, require_gpu = read_job(job)
    source = Path(spec.source["from"])
    status = job_status(job, now)
    outcome = outcome_of(status.trial)
    return {"dataset": dataset, "kind": kind, "source_study": source.parent.name,
            "source_number": trial_number(source), "seed": spec.recommender_seed, "require_gpu": require_gpu,
            "state": status.state, "attempts": status.attempts, "value": outcome["value"] if outcome else None,
            **_folder_columns(status.trial)}


def _search_root(root: str | Path) -> Path:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is no folder: no search root to export")
    return root


def _folders(parent: str | Path) -> list[Path]:
    return sorted(path for path in Path(parent).iterdir() if path.is_dir())


def _study_rows(study_dir: Path, attr_types: dict[str, set[type]]) -> list[dict]:
    """The rows of one study; adds the Python types of its params and user attrs to `attr_types`."""
    storage = open_storage(study_dir)  # reads take no lock; only appends do
    names = optuna.get_all_study_names(storage)
    if not names:
        return []  # the journal exists before the study is written into it: no trial yet
    dataset, phase, quantizer = study_parts(study_dir)
    expected = study_name(dataset, phase, quantizer)
    if names != [expected]:  # a copied journal would label its trials with another folder's study
        raise ValueError(f"{study_dir / JOURNAL} holds the studies {names}; its folder holds {expected} only")
    study = optuna.load_study(study_name=expected, storage=storage)
    trials = study.trials_dataframe(JOURNAL_ATTRS)
    # read after trials_dataframe: a later read can only add trials, so every column above gets its types
    for trial in study.get_trials(deepcopy=False):
        for prefix, attrs in (("params_", trial.params), ("user_attrs_", trial.user_attrs)):
            for name, value in attrs.items():
                attr_types.setdefault(prefix + name, set()).add(type(value))
    rows = []
    for row in trials.to_dict("records"):
        folder = trial_folder(study_dir, row["number"])
        trial = read_trial(folder)
        if row["state"] == "COMPLETE":
            _check_complete(folder, trial, row["value"])
        rows.append({"dataset": dataset, "study": study_dir.name, "phase": phase,
                     "quantizer": quantizer, **row, **_folder_columns(trial), "reaped": (folder / REAP_MARK).exists()})
    return rows


def _check_complete(folder: Path, trial: dict | None, value: float) -> None:
    outcome = outcome_of(trial)
    if outcome is None or outcome["status"] != COMPLETE or outcome["value"] != value:
        raise ValueError(f"{folder} does not hold the complete run Optuna recorded with value {value}; "
                         f"its outcome is {outcome}")


def _folder_columns(trial: dict | None) -> dict:
    """The columns a trial.json adds; None where it, or its outcome, is not written yet."""
    columns = dict.fromkeys(FOLDER_COLUMNS)
    if trial is None:
        return columns
    context = trial["context"]  # card and code keys as run_context writes them
    columns.update(host=context["host"], gpu_name=context["gpu_name"], compile=context["compile"],
                   git_commit=context["git_commit"], git_clean=context["git_status"] == [])
    outcome = outcome_of(trial)
    if outcome is not None:
        columns.update(outcome_status=outcome["status"], failure_class=outcome["failure_class"],
                       error=outcome["error"], quantizer_seconds=outcome["timings"]["quantizer_seconds"],
                       recommender_seconds=outcome["timings"]["recommender_seconds"],
                       test_seconds=outcome["timings"]["test_seconds"])
    return columns
