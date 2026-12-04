"""
Hyperparameter search with Optuna: one study per dataset, phase and quantizer; the studies of a dataset share a journal.

init creates a study and its first trials, before any worker loads it.
"""
import argparse
import itertools
from pathlib import Path

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import FixedTrial, TrialState, create_trial

from search import spaces, stages

ROOT = Path(__file__).resolve().parent.parent / "search"


def storage(root: str | Path, dataset: str) -> JournalStorage:
    return JournalStorage(JournalFileBackend(str(Path(root) / dataset / "journal.log")))


def init(root: str | Path, dataset: str, phase: str, quantizer: str, a_trial: int | None = None) -> optuna.Study:
    """Create the study; Phase A enqueues its reference or grid, Phase B adds Phase A trial `a_trial` as trial 0."""
    stages.config_parts(dataset, quantizer)  # ValueError without search configs
    if (phase == "B") != (a_trial is not None):
        raise ValueError("Phase B needs a_trial, Phase A takes none")
    grid = spaces.grid(phase, quantizer)  # ValueError for another phase
    (Path(root) / dataset).mkdir(parents=True, exist_ok=True)
    if phase == "B":
        # the Phase A trial ran the reference recommender on its own SIDs with the search seed: a Phase B trial
        source = optuna.load_study(study_name=f"A-{quantizer}", storage=storage(root, dataset)).trials[a_trial]
        # by number, not position; a pruned trial carries its last report as value, so Optuna's check is not enough
        if source.number != a_trial or source.state != TrialState.COMPLETE:
            raise ValueError(f"Phase A trial {a_trial} is no complete trial")
        fixed = FixedTrial(spaces.reference(phase, quantizer))
        spaces.space(phase, quantizer)(fixed)
        # built before the study, so a failed call leaves no study behind
        first = create_trial(params=fixed.params, distributions=fixed.distributions, value=source.value)
    study = optuna.create_study(storage=storage(root, dataset), study_name=f"{phase}-{quantizer}",
                                direction="maximize")
    if phase == "A":
        points = [dict(zip(grid, point)) for point in itertools.product(*grid.values())] if grid \
            else [spaces.reference(phase, quantizer)]
        for params in points:
            study.enqueue_trial(params)
    else:
        study.set_user_attr("a_trial", a_trial)
        study.add_trial(first)
    return study


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init_parser = commands.add_parser("init", help=init.__doc__)
    init_parser.add_argument("--root", type=Path, default=ROOT)
    init_parser.add_argument("--dataset", required=True)
    init_parser.add_argument("--phase", choices=["A", "B"], required=True)
    init_parser.add_argument("--quantizer", required=True)
    init_parser.add_argument("--a-trial", type=int)
    args = parser.parse_args(argv)
    init(args.root, args.dataset, args.phase, args.quantizer, args.a_trial)


if __name__ == "__main__":
    main()
