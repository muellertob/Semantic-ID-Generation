"""
The reaper: ends RUNNING trials whose worker died and enqueues their parameters again.

A dead worker never tells Optuna its trial ended, so the trial would stay RUNNING for good, holding a budget slot.
A trial is stale when its heartbeat is older than GRACE, or, without one, when it started more than GRACE ago.
The reaper tells FAIL and enqueues the same parameters as a new trial, at most MAX_RETRIES times per parameter set.

Every worker reaps before it asks for a trial, so reapers can meet: only the one that creates <trial>/reaped acts.
"""
import logging
from datetime import datetime
from pathlib import Path

import optuna
from optuna.exceptions import UpdateFinishedTrialError
from optuna.trial import FrozenTrial, TrialState

from search.heartbeat import alive, require_aware, stamp
from search.json_files import create_json
from search.layout import REAP_MARK, trial_folder
from search.trial_files import FAILURE_ATTR

logger = logging.getLogger(__name__)

MAX_RETRIES = 2


def is_stale(folder: str | Path, trial: FrozenTrial, now: datetime) -> bool:
    """`now` is timezone-aware; before the first beat, the trial's start time stands in for it."""
    # Optuna stores the start as the asking host's naive local time; astimezone() reads it in this host's time zone,
    # so all servers are assumed to share one. The difference is then taken in UTC, across Daylight Saving Time too.
    return not alive(folder, trial.datetime_start.astimezone(), now)


def reap(study: optuna.Study, study_dir: str | Path, now: datetime) -> list[int]:
    """End the stale RUNNING trials of `study` and enqueue their retries; returns the numbers this call reaped."""
    require_aware(now)
    reaped = []
    for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        folder = trial_folder(study_dir, trial.number)
        if not is_stale(folder, trial, now):
            continue
        folder.mkdir(parents=True, exist_ok=True)  # a worker that died right after ask() left no folder
        try:
            create_json(folder / REAP_MARK, stamp(now))
        except FileExistsError:
            continue  # another reaper has this trial
        try:
            told = study.tell(trial.number, state=TrialState.FAIL, skip_if_finished=True)
        except UpdateFinishedTrialError:  # its worker finished it between our read and our write
            continue
        if told.state != TrialState.FAIL or FAILURE_ATTR in told.user_attrs:
            continue  # its worker finished it after all (a worker's own FAIL carries its failure class)
        logger.warning("trial %d is stale: told FAIL", trial.number)
        enqueue_retry(study, trial)
        reaped.append(trial.number)
    return reaped


def enqueue_retry(study: optuna.Study, trial: FrozenTrial) -> bool:
    """Enqueue `trial`'s parameters as a new trial with user attr retry_of, unless MAX_RETRIES were used up."""
    # an enqueued trial holds its values in fixed_params until they are suggested; a worker that died before its
    # space was drawn leaves params empty
    params = {**trial.system_attrs.get("fixed_params", {}), **trial.params}
    if not params:
        logger.warning("trial %d is not retried: it died before any parameter was drawn", trial.number)
        return False
    if _retries_before(study, trial) >= MAX_RETRIES:
        logger.warning("trial %d is not retried: its parameters had %d retries", trial.number, MAX_RETRIES)
        return False
    study.enqueue_trial(params, user_attrs={"retry_of": trial.number})
    return True


def _retries_before(study: optuna.Study, trial: FrozenTrial) -> int:
    by_number = {t.number: t for t in study.get_trials(deepcopy=False)}
    retries = 0
    while "retry_of" in trial.user_attrs:
        retries += 1
        trial = by_number[trial.user_attrs["retry_of"]]
    return retries
