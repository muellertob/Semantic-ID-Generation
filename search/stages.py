"""
The stage calls of one search trial.

Each stage first writes its resolved config to <trial>/configs/ (so the trial folder records what ran) and is
then called as a function in the worker process. The driver keys (seed, paths, compile, W&B names, saving, and the
vocabulary and levels of the SID source) are set here and only here; a spec override may not set them, so the resolved
configs cannot state another seed, path or SID shape than the one used.

W&B: one project per dataset and stage, sid-search-<dataset>-quantizer and -recommender (each with its own
metrics). The group is the folder's parent (the study of a search trial, the source trial of a rerun) and the run name
<group>-<folder>; both are the same in the two projects, so a trial's two runs carry one name. RQ-KMeans fits
without W&B, so the W&B keys of its quantizer stage stay unused.
"""
import dataclasses
import json
import math
from pathlib import Path

from omegaconf import OmegaConf

import generate_semids
import test_seq2seq
import train_quantizer
import train_rqkmeans
import train_seq2seq
from search.config_io import write_resolved_config
from search.spec import TrialSpec

REPO_ROOT = Path(__file__).resolve().parent.parent

# The search configs: each stage config is merged from parts of this folder (no key is set by two parts); a dataset
# has search configs when it has a data part.
SEARCH_CONFIGS = REPO_ROOT / "config" / "search"

CHECKPOINT_METRIC = "seq2seq.checkpoint_metric"  # the objective; set by the search config only
DRIVER_KEYS = ("general.seed", "general.model_path", "general.output_path", "general.meta_json",
               "general.run_name", "general.recommender_model_dir", "general.wandb_dir", "general.compile",
               "general.wandb_project", "general.wandb_group", "general.wandb_run_name", "general.wandb_tags",
               "general.save_model", "seq2seq.codebook_size", "seq2seq.codebook_layers")


@dataclasses.dataclass(frozen=True)
class QuantizerResult:
    semids: Path
    quantizer_meta: dict
    generate_meta: dict | None  # None for RQ-KMeans, which writes its SIDs while fitting


@dataclasses.dataclass(frozen=True)
class RecommenderResult:
    best_checkpoint: Path | None  # None when the run was not tested: no checkpoint is saved
    recommender_meta: dict


def config_parts(dataset: str, quantizer: str) -> tuple[list[Path], list[Path]]:
    """The config parts of the (quantizer, recommender) stage of a dataset and quantizer."""
    if not (SEARCH_CONFIGS / "data" / f"{dataset}.yaml").is_file() \
            or not (SEARCH_CONFIGS / "quantizer" / f"{quantizer}.yaml").is_file():
        raise ValueError(f"no search configs for dataset {dataset!r} and quantizer {quantizer!r}")
    shared = [SEARCH_CONFIGS / "general.yaml", SEARCH_CONFIGS / "data" / f"{dataset}.yaml"]
    recommender = SEARCH_CONFIGS / "recommender"
    return ([*shared, SEARCH_CONFIGS / "quantizer" / f"{quantizer}.yaml"],
            [*shared, recommender / "tiger.yaml", recommender / f"{dataset}.yaml"])


def quantizer(spec: TrialSpec, folder: str | Path, compile: bool) -> QuantizerResult:
    """
    Fit the quantizer of `spec` and write the SIDs to <folder>/semids.pt.

    Neural quantizers train, then generate the SIDs from the same config; RQ-KMeans writes its SIDs itself.
    """
    if spec.semids_from is not None:
        raise ValueError(f"the quantizer stage does not run when semids_from is set ({spec.semids_from})")
    _reject_driver_keys("quantizer_overrides", spec.quantizer_overrides)
    folder = Path(folder)
    parts, _ = config_parts(spec.dataset, spec.quantizer)
    semids = folder / "semids.pt"
    quantizer_meta = folder / "meta" / "quantizer.json"
    driver = {
        "general.seed": spec.quantizer_seed,
        "general.model_path": str(folder / "checkpoints" / "quantizer.pt"),
        "general.meta_json": str(quantizer_meta),
        "general.wandb_dir": str(folder / "wandb"),
        "general.compile": compile,
        **_wandb_keys(spec, folder, compile, "quantizer"),
    }

    if spec.quantizer == "rqkmeans":
        driver["general.output_path"] = str(semids)
        driver["general.save_model"] = True  # train_rqkmeans requires the key; neural quantizers always save
        config = _write(parts, spec.quantizer_overrides, driver, folder / "configs" / "quantizer.yaml")
        train_rqkmeans.run_training(str(config))
        return QuantizerResult(semids, _read_meta(quantizer_meta), None)

    config = _write(parts, spec.quantizer_overrides, driver, folder / "configs" / "quantizer.yaml")
    train_quantizer.run_training(str(config))
    quantizer_meta_data = _read_meta(quantizer_meta)

    # the SIDs come from the config the quantizer was trained with; only the meta file differs
    generate_meta = folder / "meta" / "generate.json"
    generate_config = _write(parts, spec.quantizer_overrides, {**driver, "general.meta_json": str(generate_meta)},
                             folder / "configs" / "generate.yaml")
    generate_semids.run_generation(str(generate_config), model_path=driver["general.model_path"],
                                   output_path=str(semids))
    return QuantizerResult(semids, quantizer_meta_data, _read_meta(generate_meta))


def _sid_source(spec: TrialSpec, folder: str | Path) -> Path:
    """The folder whose quantizer made the SIDs: the source trial's when semids_from is set, else this trial's own."""
    return Path(spec.semids_from) if spec.semids_from is not None else Path(folder)


def semids_path(spec: TrialSpec, folder: str | Path) -> Path:
    """The SIDs the recommender trains on."""
    return _sid_source(spec, folder) / "semids.pt"


def _sid_shape(spec: TrialSpec, folder: str | Path) -> dict:
    """
    The vocabulary and levels the recommender must embed: codes per level and levels of the SID source's quantizer.

    Codes per level are the product of model.level_list for FSQ-type quantizers, else model.codebook_size (as
    generate-ids sets its collision limit). train_seq2seq would default both silently, so a missing config is an error.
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


def recommender_config(spec: TrialSpec, folder: str | Path, compile: bool) -> Path:
    """Write the resolved recommender config of `spec` to <folder>/configs/recommender.yaml and return its path."""
    _reject_driver_keys("recommender_overrides", spec.recommender_overrides)
    _reject_checkpoint_metric(spec.recommender_overrides)
    folder = Path(folder)
    _, parts = config_parts(spec.dataset, spec.quantizer)
    driver = {
        **_sid_shape(spec, folder),
        "general.save_model": spec.run_test,  # the search selects on validation; only tested runs need the checkpoint
        "general.seed": spec.recommender_seed,
        "general.meta_json": str(_recommender_meta(folder)),
        "general.run_name": "recommender",
        "general.recommender_model_dir": str(folder / "checkpoints"),
        "general.wandb_dir": str(folder / "wandb"),
        "general.compile": compile,
        **_wandb_keys(spec, folder, compile, "recommender"),
    }
    return _write(parts, spec.recommender_overrides, driver, folder / "configs" / "recommender.yaml")


def recommender(spec: TrialSpec, folder: str | Path, config: str | Path, on_validation) -> RecommenderResult:
    """
    Train the recommender with `config` (from recommender_config) on the SIDs of `spec`; `on_validation` is passed
    through to train_seq2seq.run_training. The best checkpoint is <folder>/checkpoints/recommender_best.pt, as named in
    the recommender meta; it is None when the run is not tested (spec.run_test False), since nothing was saved.
    """
    train_seq2seq.run_training(str(config), str(semids_path(spec, folder)), on_validation=on_validation)
    meta = _read_meta(_recommender_meta(Path(folder)))
    return RecommenderResult(Path(meta["best_model_path"]) if spec.run_test else None, meta)


def test(spec: TrialSpec, folder: str | Path, best_checkpoint: str | Path) -> dict:
    """Evaluate `best_checkpoint` on the test split with the recommender config of this trial; returns the test meta."""
    folder = Path(folder)
    test_meta = folder / "meta" / "test.json"
    # the trained config itself, so the model is tested exactly as it was trained; only the meta file differs
    config = write_resolved_config([folder / "configs" / "recommender.yaml"], {"general.meta_json": str(test_meta)},
                                   folder / "configs" / "test.yaml")
    test_seq2seq.run_testing(str(config), str(semids_path(spec, folder)), model_path=str(best_checkpoint))
    return _read_meta(test_meta)


def _write(parts: list[Path], overrides: dict, driver: dict, dest: Path) -> Path:
    return write_resolved_config(parts, {**overrides, **driver}, dest, allow_new=DRIVER_KEYS)


def _wandb_keys(spec: TrialSpec, folder: Path, compile: bool, stage: str) -> dict:
    folder = folder.absolute()  # both names from the same path, also for a relative folder
    group = folder.parent.name
    return {"general.wandb_project": f"sid-search-{spec.dataset}-{stage}",
            "general.wandb_group": group,
            "general.wandb_run_name": f"{group}-{folder.name}",  # no "/": it also names W&B artifacts
            "general.wandb_tags": [spec.phase, spec.quantizer, "compile" if compile else "eager"]}


def _recommender_meta(folder: Path) -> Path:
    return folder / "meta" / "recommender.json"


def _reject_driver_keys(name: str, overrides: dict) -> None:
    driver_keys = sorted(key for key in overrides if key in DRIVER_KEYS)
    if driver_keys:
        raise ValueError(f"{name} must not set driver keys: {driver_keys}")


def _reject_checkpoint_metric(overrides: dict) -> None:
    # the objective is validation NDCG@10 as the search config sets it; another metric would select checkpoints
    # and report values on another scale than every other trial of the study
    # the key itself, a key below it, or a section above it that holds it
    keys = sorted(key for key in overrides if key == CHECKPOINT_METRIC or key.startswith(f"{CHECKPOINT_METRIC}.")
                  or CHECKPOINT_METRIC.startswith(f"{key}."))
    if keys:
        raise ValueError(f"recommender_overrides must not set the checkpoint metric: {keys}")


def _read_meta(path: Path) -> dict:
    if not path.exists():
        raise RuntimeError(f"the stage finished without writing its meta file {path}")
    with open(path) as f:
        return json.load(f)
