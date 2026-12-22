"""
One search trial or rerun in its own folder: its spec, the stages and run_trial.

Each stage writes its resolved config to <trial>/configs/, then runs in this process. The driver keys (seed, paths,
W&B names, whether the model is saved, and the vocabulary and levels of the SIDs) are set only here and win over the
spec's overrides.

W&B has one project per dataset and stage (sid-search-<dataset>-quantizer, sid-search-<dataset>-recommender). A run's
group is the name of the trial folder's parent (the study, or final-<quantizer>) and its name <group>-<folder>, so
the two runs of a trial share one name.

The SASRec baseline (quantizer "sasrec") has no quantizer stage: its recommender trains on item ids, for the SID
models' number of epochs on the dataset.
"""
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import optuna
from omegaconf import OmegaConf

import generate_semids
import test_sasrec
import test_seq2seq
import train_quantizer
import train_rqkmeans
import train_sasrec
import train_seq2seq
from search.config_io import write_resolved_config
from search.spaces import SASREC_NAME
from utils.checkpoint import get_checkpoint_metric

# each stage config is merged from disjoint parts of this folder
SEARCH_CONFIGS = Path(__file__).resolve().parent.parent / "config" / "search"
DRIVER_KEYS = ("general.seed", "general.model_path", "general.output_path", "general.meta_json",
               "general.run_name", "general.recommender_model_dir", "general.wandb_dir",
               "general.wandb_project", "general.wandb_group", "general.wandb_run_name", "general.wandb_tags",
               "general.save_model", "seq2seq.codebook_size", "seq2seq.codebook_layers")


@dataclasses.dataclass(frozen=True)
class TrialSpec:
    """
    phase: A, B, confirm or final (used as a W&B tag). seed: of every stage. semids_from: the trial folder whose SIDs
    the recommender trains on; the quantizer stage is then skipped and quantizer_overrides go unused; None fits a new
    quantizer. run_test: save the best checkpoint and test it (final runs).
    """
    dataset: str
    quantizer: str  # or SASREC_NAME
    phase: str
    quantizer_overrides: dict[str, Any]
    recommender_overrides: dict[str, Any]
    seed: int
    semids_from: str | None
    run_test: bool


def run_trial(spec: TrialSpec, folder: str | Path, trial: optuna.Trial | optuna.trial.FixedTrial) -> float:
    """
    Run the stages of `spec` in a new `folder` and return the trainer's best value of the config's checkpoint metric;
    a collision overflow prunes the trial and marks it infeasible.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    try:
        return _run_stages(spec, folder, trial)
    except generate_semids.CollisionOverflowError as error:
        trial.set_user_attr("infeasible", True)
        raise optuna.TrialPruned(str(error)) from error


def _run_stages(spec: TrialSpec, folder: Path, trial) -> float:
    if spec.semids_from is None and spec.quantizer != SASREC_NAME:
        quantizer(spec, folder)
    config = recommender_config(spec, folder)
    name, k = get_checkpoint_metric(OmegaConf.load(config), section=_section(spec))
    metric = f"{name}@{k}"
    best = []  # the trainer's best checkpoint value after each validation

    def on_validation(record: dict) -> bool:
        trial.report(record[metric], record["global_step"])
        best.append(record[f"best_{metric}"])
        return False  # never stops the run

    best_checkpoint = recommender(spec, folder, config, on_validation)
    if not best:
        raise ValueError("no validation records")
    if spec.run_test:
        test(spec, folder, best_checkpoint)
    return best[-1]


def config_parts(dataset: str, quantizer: str) -> tuple[list[Path], list[Path]]:
    """The config parts of the quantizer stage (none for SASRec) and of the recommender stage."""
    data = SEARCH_CONFIGS / "data" / f"{dataset}.yaml"
    budget = SEARCH_CONFIGS / "recommender" / f"{dataset}.yaml"  # the SID recommender's epochs, SASRec's too
    quantizer_part = SEARCH_CONFIGS / "quantizer" / f"{quantizer}.yaml"
    if not (data.is_file() and budget.is_file() and (quantizer == SASREC_NAME or quantizer_part.is_file())):
        raise ValueError(f"no search configs for dataset {dataset!r} and quantizer {quantizer!r}")
    shared = [SEARCH_CONFIGS / "general.yaml", SEARCH_CONFIGS / "data" / f"{dataset}.yaml"]
    recommender = SEARCH_CONFIGS / "recommender"
    if quantizer == SASREC_NAME:
        return [], [*shared, recommender / "sasrec.yaml"]
    return ([*shared, SEARCH_CONFIGS / "quantizer" / f"{quantizer}.yaml"],
            [*shared, recommender / "tiger.yaml", recommender / f"{dataset}.yaml"])


def search_epochs(dataset: str) -> int:
    """The SID recommender's epochs on `dataset` in a search trial (its step budget); SASRec trains as many."""
    return OmegaConf.load(SEARCH_CONFIGS / "recommender" / f"{dataset}.yaml").seq2seq.num_epochs


def quantizer(spec: TrialSpec, folder: str | Path) -> None:
    """
    Fit the quantizer and write the SIDs to <folder>/semids.pt: RQ-KMeans writes them while fitting, a neural quantizer
    generates them after training.
    """
    folder = Path(folder)
    parts, _ = config_parts(spec.dataset, spec.quantizer)
    semids = folder / "semids.pt"
    driver = {
        "general.seed": spec.seed,
        "general.model_path": str(folder / "checkpoints" / "quantizer.pt"),
        "general.meta_json": str(folder / "meta" / "quantizer.json"),
        "general.wandb_dir": str(folder / "wandb"),
        **_wandb_keys(spec, folder, "quantizer"),
    }

    if spec.quantizer == "rqkmeans":
        driver["general.output_path"] = str(semids)
        driver["general.save_model"] = True  # train_rqkmeans requires the key; neural quantizers always save
        config = _write(parts, spec.quantizer_overrides, driver, folder / "configs" / "quantizer.yaml")
        train_rqkmeans.run_training(str(config))
        return

    config = _write(parts, spec.quantizer_overrides, driver, folder / "configs" / "quantizer.yaml")
    train_quantizer.run_training(str(config))
    # the SIDs come from the config the quantizer was trained with; only the meta file differs
    generate_meta = folder / "meta" / "generate.json"
    generate_config = _write(parts, spec.quantizer_overrides, {**driver, "general.meta_json": str(generate_meta)},
                             folder / "configs" / "generate.yaml")
    generate_semids.run_generation(str(generate_config), model_path=driver["general.model_path"],
                                   output_path=str(semids))


def _sid_source(spec: TrialSpec, folder: str | Path) -> Path:
    """The folder whose quantizer made the SIDs: semids_from if set, else this trial's folder."""
    return Path(spec.semids_from) if spec.semids_from is not None else Path(folder)


def _semids_path(spec: TrialSpec, folder: str | Path) -> Path:
    """The SIDs the recommender trains on."""
    return _sid_source(spec, folder) / "semids.pt"


def _sid_shape(spec: TrialSpec, folder: str | Path) -> dict:
    """
    The vocabulary (codes per level) and levels of the SID source's quantizer, which the recommender embeds. Codes per
    level are the product of level_list for FSQ-type quantizers, else codebook_size, as generate_semids sets its
    collision limit. A missing quantizer config is an error, since train_seq2seq would silently use its defaults.
    """
    path = _sid_source(spec, folder) / "configs" / "quantizer.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"the SID source has no quantizer config: {path}")
    model = OmegaConf.load(path).model
    if "level_list" in model:
        codes = math.prod(model.level_list)
    else:
        codes = model.codebook_size
    return {"seq2seq.codebook_size": codes, "seq2seq.codebook_layers": model.codebook_layers}


def recommender_config(spec: TrialSpec, folder: str | Path) -> Path:
    """Write the resolved recommender config to <folder>/configs/recommender.yaml and return its path."""
    folder = Path(folder)
    _, parts = config_parts(spec.dataset, spec.quantizer)
    driver = {
        **({} if spec.quantizer == SASREC_NAME else _sid_shape(spec, folder)),
        "general.save_model": spec.run_test,  # the search selects on validation; only tested runs need the checkpoint
        "general.seed": spec.seed,
        "general.meta_json": str(_recommender_meta(folder)),
        "general.run_name": "recommender",
        "general.recommender_model_dir": str(folder / "checkpoints"),
        "general.wandb_dir": str(folder / "wandb"),
        **_wandb_keys(spec, folder, "recommender"),
    }
    dest = folder / "configs" / "recommender.yaml"
    if spec.quantizer == SASREC_NAME:
        # the budget is no part's key, so it is set below the overrides: a final run doubles it
        epochs = {"sasrec.num_epochs": search_epochs(spec.dataset)}
        return write_resolved_config(parts, {**epochs, **spec.recommender_overrides, **driver}, dest,
                                     allow_new=(*DRIVER_KEYS, "sasrec.num_epochs"))
    return _write(parts, spec.recommender_overrides, driver, dest)


def recommender(spec: TrialSpec, folder: str | Path, config: str | Path, on_validation) -> Path | None:
    """
    Train the recommender with `config` on the SIDs of `spec`; return the best checkpoint of a tested run, None for an
    untested one (it saves no checkpoint).
    """
    if spec.quantizer == SASREC_NAME:
        train_sasrec.run_training(str(config), on_validation=on_validation)
    else:
        train_seq2seq.run_training(str(config), str(_semids_path(spec, folder)), on_validation=on_validation)
    if not spec.run_test:
        return None
    with open(_recommender_meta(Path(folder))) as f:
        return Path(json.load(f)["best_model_path"])


def test(spec: TrialSpec, folder: str | Path, best_checkpoint: str | Path) -> None:
    """Evaluate `best_checkpoint` on the test split with its trained config; only the meta file differs (test.json)."""
    folder = Path(folder)
    test_meta = folder / "meta" / "test.json"
    config = write_resolved_config([folder / "configs" / "recommender.yaml"], {"general.meta_json": str(test_meta)},
                                   folder / "configs" / "test.yaml")
    if spec.quantizer == SASREC_NAME:
        test_sasrec.run_testing(str(config), str(best_checkpoint))
    else:
        test_seq2seq.run_testing(str(config), str(_semids_path(spec, folder)), model_path=str(best_checkpoint))


def _write(parts: list[Path], overrides: dict, driver: dict, dest: Path) -> Path:
    return write_resolved_config(parts, {**overrides, **driver}, dest, allow_new=DRIVER_KEYS)


def _wandb_keys(spec: TrialSpec, folder: Path, stage: str) -> dict:
    folder = folder.absolute()  # both names from the same path, also for a relative folder
    group = folder.parent.name
    return {"general.wandb_project": f"sid-search-{spec.dataset}-{stage}",
            "general.wandb_group": group,
            "general.wandb_run_name": f"{group}-{folder.name}",  # no "/": it also names W&B artifacts
            "general.wandb_tags": [spec.phase, spec.quantizer]}


def _section(spec: TrialSpec) -> str:
    """The recommender's config section."""
    return "sasrec" if spec.quantizer == SASREC_NAME else "seq2seq"


def _recommender_meta(folder: Path) -> Path:
    return folder / "meta" / "recommender.json"
