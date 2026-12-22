"""
Tests for search/stages.py: each stage config is its parts plus the spec's overrides plus the driver keys, the stages
read the right SIDs; run_trial reports each validation value to the trial and returns the best one. The stage
functions are mocked (the recommender's mock writes its meta file, as the real one does); search trials are trials
of an in-memory study, reruns FixedTrials. The SASRec baseline runs on the repo's search configs.
"""
import dataclasses
import json
from pathlib import Path
from unittest.mock import Mock, call, patch

import optuna
import pytest
from omegaconf import OmegaConf

from generate_semids import CollisionOverflowError
from search import stages
from search.config_io import write_resolved_config

# Quantizer base used for every quantizer in these tests (patched in as its only config part):
# | key                | base  | after quantizer() with SPEC                                         |
# |--------------------|-------|---------------------------------------------------------------------|
# | model.beta         | 6.0   | 0.25 (spec override)                                                |
# | general.seed       | 10    | 7 (SPEC.seed; not 42, so a stage that fixes the search seed fails)  |
# | general.use_wandb  | False | False (not a driver key, kept)                                      |
# | general.model_path | -     | <f>/checkpoints/quantizer.pt (inside the trial folder)              |
# | general.meta_json  | -     | <f>/meta/quantizer.json (generate: meta/generate.json)              |
# | general.wandb_dir  | -     | <f>/wandb                                                           |
# | general.wandb_*    | -     | project sid-search-toys-quantizer, group A-rqvae (the study folder), |
# |                    |       | name A-rqvae-trial_0007, tags [A, rqvae]                            |
QUANTIZER_BASE_YAML = """\
model:
  beta: 6.0
general:
  seed: 10
  use_wandb: false
"""

SPEC = stages.TrialSpec(dataset="toys", quantizer="rqvae", phase="A", quantizer_overrides={"model.beta": 0.25},
                        recommender_overrides={"seq2seq.dropout": 0.2}, seed=7, semids_from=None, run_test=False)
# Recommender base (patched in as its only config part):
# | key                           | base  | after recommender_config() with SPEC                              |
# |-------------------------------|-------|-------------------------------------------------------------------|
# | seq2seq.dropout               | 0.1   | 0.2 (spec override)                                               |
# | general.seed                  | 10    | 7 (SPEC.seed; not 42, as for the quantizer)                       |
# | general.compile               | True  | True (a config key, not set by the driver)                        |
# | general.use_wandb             | False | False (not a driver key, kept)                                    |
# | general.run_name              | -     | "recommender" (so the checkpoint is checkpoints/recommender_best.pt) |
# | general.recommender_model_dir | -     | <f>/checkpoints (inside the trial folder)                         |
# | general.save_model            | -     | False (SPEC.run_test; True for a tested run)                      |
# | seq2seq.codebook_size         | -     | 256 (SID source's configs/quantizer.yaml: SOURCE_MODEL)           |
# | seq2seq.codebook_layers       | -     | 3 (same file)                                                     |
# | general.meta_json             | -     | <f>/meta/recommender.json (test: meta/test.json)                  |
# | general.wandb_dir             | -     | <f>/wandb                                                         |
# | general.wandb_*               | -     | as for the quantizer, project sid-search-toys-recommender         |
RECOMMENDER_BASE_YAML = """\
seq2seq:
  dropout: 0.1
general:
  seed: 10
  compile: true
  use_wandb: false
"""
SPEC_TESTED = dataclasses.replace(SPEC, run_test=True)
SOURCE_TRIAL = "/search/toys/A-rqvae/trial_0003"  # a name only: the mocked stages never read the folder
# model block of the SID source's configs/quantizer.yaml unless a test sets another (RQ-VAE style)
SOURCE_MODEL = {"codebook_size": 256, "codebook_layers": 3}


def _load(path):
    return OmegaConf.to_container(OmegaConf.load(path))


def _write_quantizer_config(folder, model=SOURCE_MODEL):
    """The configs/quantizer.yaml a quantizer stage leaves in its trial folder (only the model block is read)."""
    path = Path(folder) / "configs" / "quantizer.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save({"model": model}, path)


@pytest.fixture
def quantizer_mocks(tmp_path, monkeypatch):
    """Patches the config parts to one small YAML and mocks the three quantizer functions; returns (folder, mocks)."""
    base = tmp_path / "quantizer_base.yaml"
    base.write_text(QUANTIZER_BASE_YAML)
    monkeypatch.setattr(stages, "config_parts", lambda dataset, quantizer: ([base], [Path("unused.yaml")]))
    with patch.object(stages.train_quantizer, "run_training") as quantizer, \
            patch.object(stages.train_rqkmeans, "run_training") as rqkmeans, \
            patch.object(stages.generate_semids, "run_generation") as generate:
        yield tmp_path / "A-rqvae" / "trial_0007", {"train": quantizer, "rqkmeans": rqkmeans, "generate": generate}


def _expected_quantizer_config(folder, meta_name):
    return {
        "model": {"beta": 0.25},
        "general": {"seed": 7, "use_wandb": False, "model_path": f"{folder}/checkpoints/quantizer.pt",
                    "meta_json": f"{folder}/meta/{meta_name}", "wandb_dir": f"{folder}/wandb",
                    "wandb_project": "sid-search-toys-quantizer", "wandb_group": "A-rqvae",
                    "wandb_run_name": "A-rqvae-trial_0007", "wandb_tags": ["A", "rqvae"]},
    }


# ---- config parts ---------------------------------------------------------------------------------------------

SEARCH = stages.SEARCH_CONFIGS
PAIRS = [(dataset, quantizer) for dataset in ("toys", "music4all_onion")
         for quantizer in ("rqvae", "rqkmeans", "fsq", "rfsq")]
# KuaiRec has no old per-dataset configs, so it stays out of PAIRS (the old-config tests use PAIRS)
KUAIREC_PAIRS = [("kuairec", quantizer) for quantizer in ("rqvae", "rqkmeans", "fsq", "rfsq")]


def test_fsq_trial_gets_its_dataset_parts_and_no_vocabulary_part():
    # the vocabulary comes from the SID source's quantizer config, so the recommender has no part for it
    assert stages.config_parts("toys", "fsq") == (
        [SEARCH / "general.yaml", SEARCH / "data/toys.yaml", SEARCH / "quantizer/fsq.yaml"],
        [SEARCH / "general.yaml", SEARCH / "data/toys.yaml", SEARCH / "recommender/tiger.yaml",
         SEARCH / "recommender/toys.yaml"])


def test_rqvae_trial_on_onion_gets_the_onion_parts():
    # the Onion data and step budget
    assert stages.config_parts("music4all_onion", "rqvae") == (
        [SEARCH / "general.yaml", SEARCH / "data/music4all_onion.yaml", SEARCH / "quantizer/rqvae.yaml"],
        [SEARCH / "general.yaml", SEARCH / "data/music4all_onion.yaml", SEARCH / "recommender/tiger.yaml",
         SEARCH / "recommender/music4all_onion.yaml"])


def test_rqvae_trial_on_kuairec_gets_the_kuairec_parts():
    # the driver finds a dataset by its file names
    assert stages.config_parts("kuairec", "rqvae") == (
        [SEARCH / "general.yaml", SEARCH / "data/kuairec.yaml", SEARCH / "quantizer/rqvae.yaml"],
        [SEARCH / "general.yaml", SEARCH / "data/kuairec.yaml", SEARCH / "recommender/tiger.yaml",
         SEARCH / "recommender/kuairec.yaml"])


DATASETS = ("toys", "music4all_onion", "kuairec")
SASREC_PAIRS = [(dataset, "sasrec") for dataset in DATASETS]


@pytest.mark.parametrize("dataset", DATASETS)
def test_sasrec_trial_gets_the_shared_parts_its_own_recommender_part_and_no_quantizer_part(dataset):
    # no TIGER or dataset recommender part, so no seq2seq keys reach the SASRec config
    assert stages.config_parts(dataset, "sasrec") == (
        [], [SEARCH / "general.yaml", SEARCH / f"data/{dataset}.yaml", SEARCH / "recommender/sasrec.yaml"])


@pytest.mark.parametrize("dataset, quantizer", PAIRS + KUAIREC_PAIRS + SASREC_PAIRS)
def test_every_config_part_exists(dataset, quantizer):
    quantizer_parts, recommender_parts = stages.config_parts(dataset, quantizer)
    assert [part for part in quantizer_parts + recommender_parts if not part.is_file()] == []


@pytest.mark.parametrize("dataset, quantizer", [("toys", "opq"), ("beauty", "rqvae"), ("beauty", "sasrec")])
def test_unknown_dataset_or_quantizer_is_rejected(dataset, quantizer):
    with pytest.raises(ValueError) as excinfo:
        stages.config_parts(dataset, quantizer)
    assert str(excinfo.value) == f"no search configs for dataset {dataset!r} and quantizer {quantizer!r}"


def _merged(parts, tmp_path):
    """The config a stage would get from `parts` without overrides, as a dict."""
    return _load(write_resolved_config(parts, {}, tmp_path / "merged.yaml"))


def _leaf_keys(node, prefix=""):
    keys = []
    for name, value in node.items():
        keys += _leaf_keys(value, f"{prefix}{name}.") if isinstance(value, dict) else [f"{prefix}{name}"]
    return keys


@pytest.mark.parametrize("dataset, quantizer", PAIRS)
def test_no_config_part_sets_a_driver_key(dataset, quantizer, tmp_path):
    # the stages set these keys; a value in a part would be a second place that is never used
    parts_with_driver_keys = [[key for key in _leaf_keys(_merged(parts, tmp_path)) if key in stages.DRIVER_KEYS]
                              for parts in stages.config_parts(dataset, quantizer)]
    assert parts_with_driver_keys == [[], []]


# The merged search configs are the configs the decided defaults were run with: the old base config of the pair plus
# the overrides of its default entry in run_experiments.py (RQ_VAE_cal_b025_lr001_20k, FSQ_20k, RQ_KMeans,
# RFSQ_Fixed_866_20k, whose overrides the Toys RFSQ default shares), driver keys left out. Named differences only:
# | config             | key                             | old | search              | why                       |
# |--------------------|---------------------------------|-----|---------------------|---------------------------|
# | fsq                | model.latent_dimension          | 30  | 36                  | 2, 3 and 4 chunks fit     |
# | rfsq               | model.quantizer_dropout         | 0.0 | 0.5                 | DAC's final choice        |
# | every stage        | general.save_model              | True| -                   | driver key (unread by     |
# |                    |                                 |     |                     | train_quantizer)          |
# | every quantizer    | general.compile                 | -   | True                | shared part: every search |
# |                    |                                 |     |                     | card compiles; unread by  |
# |                    |                                 |     |                     | train_rqkmeans            |
# | rqkmeans           | general.use_wandb               | -   | True                | shared part; unread       |
# | rqkmeans           | general.wandb_log_artifacts     | -   | False               | shared part; unread       |
# | rqkmeans           | general.wandb_entity            | -   | the W&B entity      | shared part; unread       |
# | rqkmeans           | general.wandb_project_quantizer | -   | mt-<data>-quantizer | shared part; unread       |
# | recommender (Toys) | general.wandb_project_quantizer | -   | mt-amazon-quantizer | = train_seq2seq's default |
# | recommender        | seq2seq.warmup_steps            | -   | 10000               | read by Phase B's cosine  |
# | recommender        | seq2seq.lr_min_ratio            | -   | 0.1                 | read by Phase B's cosine  |
# | recommender        | seq2seq.codebook_size           | 256 | -                   | driver key (SID source)   |
# |                    |                                 | /288|                     |                           |
# | recommender        | seq2seq.codebook_layers         | 3   | -                   | driver key (SID source)   |
RQVAE_DEFAULTS = {"model.commit_all_levels": True, "model.beta": 0.25, "train.num_epochs": 20000,
                  "train.learning_rate": 0.01}
OLD_CONFIGS = {
    ("toys", "rqvae"): ("rq-vae/amazon_toy_tiger_gts.yaml", RQVAE_DEFAULTS, "recommender/amazon_toy_grid_gts.yaml"),
    ("toys", "rqkmeans"): ("rq-kmeans/amazon_toy_rqkmeans_gts.yaml", {}, "recommender/amazon_toy_grid_gts.yaml"),
    ("toys", "fsq"): ("fsq/amazon_toy_gts.yaml", {"train.num_epochs": 20000},
                      "recommender/amazon_toy_grid_fsq_gts.yaml"),
    ("toys", "rfsq"): ("fsq/amazon_toy_rfsq_fixed_gts.yaml", {"train.num_epochs": 20000},
                       "recommender/amazon_toy_grid_fsq_gts.yaml"),
    ("music4all_onion", "rqvae"): ("rq-vae/onion_tiger_gts.yaml", RQVAE_DEFAULTS, "recommender/onion_grid_gts.yaml"),
    ("music4all_onion", "rqkmeans"): ("rq-kmeans/onion_rqkmeans_gts.yaml", {}, "recommender/onion_grid_gts.yaml"),
    ("music4all_onion", "fsq"): ("fsq/onion_gts.yaml", {"train.num_epochs": 20000},
                                 "recommender/onion_grid_fsq_gts.yaml"),
    ("music4all_onion", "rfsq"): ("fsq/onion_rfsq_fixed_gts.yaml", {"train.num_epochs": 20000},
                                  "recommender/onion_grid_fsq_gts.yaml"),
}
DECIDED = {"fsq": {"model.latent_dimension": 36}, "rfsq": {"model.quantizer_dropout": 0.5}}
W_AND_B = {"general.use_wandb": True, "general.wandb_log_artifacts": False,
           "general.wandb_entity": "tobias-mueller99-johannes-kepler-universit-t-linz"}
QUANTIZER_PROJECT = {"toys": "mt-amazon-quantizer", "music4all_onion": "mt-onion-quantizer"}


def _old_config(path, overrides):
    """An old config with `overrides` set and the driver keys left out, as a dict."""
    config = OmegaConf.load(stages.SEARCH_CONFIGS.parent / path)
    for key, value in overrides.items():
        OmegaConf.update(config, key, value, force_add=True)
    for key in stages.DRIVER_KEYS:
        section, name = key.split(".")
        if section in config:  # a quantizer config has no seq2seq section
            config[section].pop(name, None)
    return OmegaConf.to_container(config)


@pytest.mark.parametrize("dataset, quantizer", PAIRS)
def test_search_quantizer_config_is_the_old_default_run_up_to_the_named_differences(dataset, quantizer, tmp_path):
    old_path, defaults, _ = OLD_CONFIGS[(dataset, quantizer)]
    added = {"general.compile": True}
    if quantizer == "rqkmeans":
        added.update({**W_AND_B, "general.wandb_project_quantizer": QUANTIZER_PROJECT[dataset]})
    expected = _old_config(old_path, {**defaults, **DECIDED.get(quantizer, {}), **added})
    assert _merged(stages.config_parts(dataset, quantizer)[0], tmp_path) == expected


@pytest.mark.parametrize("dataset, quantizer", PAIRS)
def test_search_recommender_config_is_the_old_reference_up_to_the_named_differences(dataset, quantizer, tmp_path):
    _, _, old_path = OLD_CONFIGS[(dataset, quantizer)]
    expected = _old_config(old_path, {"general.wandb_project_quantizer": QUANTIZER_PROJECT[dataset],
                                      "seq2seq.warmup_steps": 10000, "seq2seq.lr_min_ratio": 0.1})
    assert _merged(stages.config_parts(dataset, quantizer)[1], tmp_path) == expected

# ---- quantizer stage ------------------------------------------------------------------------------------------

def test_neural_quantizer_trains_on_base_plus_overrides_plus_driver_keys(quantizer_mocks):
    folder, mocks = quantizer_mocks
    stages.quantizer(SPEC, folder)
    assert mocks["train"].call_args_list == [call(str(folder / "configs" / "quantizer.yaml"))]
    assert _load(folder / "configs" / "quantizer.yaml") == _expected_quantizer_config(folder, "quantizer.json")


def test_generate_uses_the_training_config_with_its_own_meta_file(quantizer_mocks):
    # the SIDs must come from the config the quantizer was trained with
    folder, mocks = quantizer_mocks
    stages.quantizer(SPEC, folder)
    assert mocks["generate"].call_args_list == [call(str(folder / "configs" / "generate.yaml"),
                                                     model_path=str(folder / "checkpoints" / "quantizer.pt"),
                                                     output_path=str(folder / "semids.pt"))]
    assert _load(folder / "configs" / "generate.yaml") == _expected_quantizer_config(folder, "generate.json")


def test_a_driver_key_in_the_overrides_is_overwritten_by_the_driver(quantizer_mocks):
    # the resolved config must state the seed that ran: the spec's 7, not the override's 1
    folder, _ = quantizer_mocks
    stages.quantizer(dataclasses.replace(SPEC, quantizer_overrides={"model.beta": 0.25, "general.seed": 1}), folder)
    assert _load(folder / "configs" / "quantizer.yaml") == _expected_quantizer_config(folder, "quantizer.json")


def test_rqkmeans_writes_its_semids_while_fitting_and_skips_generate(quantizer_mocks):
    folder, mocks = quantizer_mocks
    stages.quantizer(dataclasses.replace(SPEC, quantizer="rqkmeans"), folder)
    expected = _expected_quantizer_config(folder, "quantizer.json")
    expected["general"]["output_path"] = f"{folder}/semids.pt"
    expected["general"]["save_model"] = True  # train_rqkmeans requires the key
    expected["general"]["wandb_tags"] = ["A", "rqkmeans"]  # the tag follows the spec
    assert mocks["rqkmeans"].call_args_list == [call(str(folder / "configs" / "quantizer.yaml"))]
    assert _load(folder / "configs" / "quantizer.yaml") == expected
    assert mocks["generate"].call_count == 0


# ---- recommender stage and test ------------------------------------------------------------------------------

def _writes_recommender_meta(config_path, *args, **kwargs):
    """Side effect of the mocked train_seq2seq.run_training: the recommender meta the real one writes."""
    general = OmegaConf.load(config_path).general
    meta = {"recommender_run_name": general.run_name,
            "best_model_path": f"{general.recommender_model_dir}/{general.run_name}_best.pt"}
    Path(general.meta_json).parent.mkdir(parents=True, exist_ok=True)
    Path(general.meta_json).write_text(json.dumps(meta))


def _on_validation(record):
    return False


def _recommender(spec, folder):
    return stages.recommender(spec, folder, stages.recommender_config(spec, folder), _on_validation)


@pytest.fixture
def recommender_mocks(tmp_path, monkeypatch):
    """Patches the recommender config parts to one small YAML, mocks training and testing; returns (folder, mocks)."""
    base = tmp_path / "recommender_base.yaml"
    base.write_text(RECOMMENDER_BASE_YAML)
    monkeypatch.setattr(stages, "config_parts", lambda dataset, quantizer: ([Path("unused.yaml")], [base]))
    folder = tmp_path / "A-rqvae" / "trial_0007"
    _write_quantizer_config(folder)  # the quantizer stage ran before: its config names the SIDs' shape
    with patch.object(stages.train_seq2seq, "run_training", side_effect=_writes_recommender_meta) as train, \
            patch.object(stages.test_seq2seq, "run_testing") as test:
        yield folder, {"train": train, "test": test}


@pytest.fixture
def source_trial(tmp_path):
    """The folder of another trial whose SIDs a run reuses (semids_from), with its quantizer config; its path."""
    folder = tmp_path / "A-rqvae" / "trial_0003"
    _write_quantizer_config(folder)
    return str(folder)


def _expected_recommender_config(folder, meta_name, save_model=False):
    return {
        "seq2seq": {"dropout": 0.2, "codebook_size": 256, "codebook_layers": 3},
        "general": {"seed": 7, "compile": True, "use_wandb": False, "meta_json": f"{folder}/meta/{meta_name}",
                    "save_model": save_model,
                    "run_name": "recommender", "recommender_model_dir": f"{folder}/checkpoints",
                    "wandb_dir": f"{folder}/wandb", "wandb_project": "sid-search-toys-recommender",
                    "wandb_group": "A-rqvae", "wandb_run_name": "A-rqvae-trial_0007",
                    "wandb_tags": ["A", "rqvae"]},
    }


def test_recommender_trains_on_base_plus_overrides_plus_driver_keys(recommender_mocks):
    folder, mocks = recommender_mocks
    _recommender(SPEC, folder)
    assert mocks["train"].call_args_list == [call(str(folder / "configs" / "recommender.yaml"),
                                                  str(folder / "semids.pt"),
                                                  on_validation=_on_validation)]
    assert _load(folder / "configs" / "recommender.yaml") == _expected_recommender_config(folder, "recommender.json")


def test_recommender_with_semids_from_trains_on_the_source_trials_semids(recommender_mocks, source_trial):
    # Phase B and recommender-only reruns train on the SIDs of the trial they start from
    folder, mocks = recommender_mocks
    spec = dataclasses.replace(SPEC, quantizer_overrides={}, semids_from=source_trial)
    _recommender(spec, folder)
    assert mocks["train"].call_args_list == [call(str(folder / "configs" / "recommender.yaml"),
                                                  f"{source_trial}/semids.pt", on_validation=_on_validation)]


@pytest.mark.parametrize("run_test", [False, True])
def test_recommender_saves_its_checkpoint_only_when_the_run_is_tested(recommender_mocks, run_test):
    # the search selects on validation; only tested reruns need the checkpoint
    folder, _ = recommender_mocks
    spec = dataclasses.replace(SPEC, run_test=run_test)
    assert _load(stages.recommender_config(spec, folder)) == _expected_recommender_config(
        folder, "recommender.json", save_model=run_test)


def test_untested_recommender_returns_no_checkpoint(recommender_mocks):
    # the meta still names best_model_path, but no file was written there
    folder, _ = recommender_mocks
    assert _recommender(SPEC, folder) is None


def test_tested_recommender_returns_the_best_checkpoint_named_in_the_recommender_meta(recommender_mocks):
    folder, _ = recommender_mocks
    assert _recommender(SPEC_TESTED, folder) == folder / "checkpoints" / "recommender_best.pt"


# codes per level = product of level_list if present, else codebook_size:
# | model of the source's quantizer config      | codes | why                                              |
# |---------------------------------------------|-------|--------------------------------------------------|
# | level_list [4,4,4,4]                        | 256   | 4*4*4*4 (sum 16)                                 |
# | level_list [8,6,6]                          | 288   | 8*6*6 (sum 20)                                   |
# | codebook_size 256                           | 256   | RQ-VAE style, no level_list                      |
# | level_list [8,6,6] and codebook_size 256    | 288   | the grid defines the codes, not a leftover size  |
@pytest.mark.parametrize("model, codes", [({"level_list": [4, 4, 4, 4]}, 256), ({"level_list": [8, 6, 6]}, 288),
                                          ({"codebook_size": 256}, 256),
                                          ({"level_list": [8, 6, 6], "codebook_size": 256}, 288)])
def test_recommender_vocabulary_is_the_codes_per_level_of_the_sid_sources_quantizer(recommender_mocks, model, codes):
    # the recommender must embed exactly the codes the SIDs can hold
    folder, _ = recommender_mocks
    _write_quantizer_config(folder, {**model, "codebook_layers": 3})
    seq2seq = _load(stages.recommender_config(SPEC, folder))["seq2seq"]
    assert seq2seq == {"dropout": 0.2, "codebook_size": codes, "codebook_layers": 3}


def test_recommender_levels_are_the_levels_of_the_sid_sources_quantizer(recommender_mocks):
    # the L ablation changes the levels in Stage 1 only; train_seq2seq would default to 3 silently
    folder, _ = recommender_mocks
    _write_quantizer_config(folder, {"codebook_size": 256, "codebook_layers": 4})
    seq2seq = _load(stages.recommender_config(SPEC, folder))["seq2seq"]
    assert seq2seq == {"dropout": 0.2, "codebook_size": 256, "codebook_layers": 4}


def test_recommender_shape_comes_from_the_semids_from_trial_not_from_its_own_folder(recommender_mocks, tmp_path):
    # Phase B and Stage-2 reruns train on another trial's SIDs; their own folder holds no quantizer config
    folder = tmp_path / "B-fsq" / "trial_0001_seed7"
    source = tmp_path / "A-fsq" / "trial_0003"
    # 2^8 = 256 codes per level and 3 levels, both read from the source trial
    _write_quantizer_config(source, {"level_list": [2, 2, 2, 2, 2, 2, 2, 2], "codebook_layers": 3})
    spec = dataclasses.replace(SPEC, quantizer_overrides={}, semids_from=str(source))
    seq2seq = _load(stages.recommender_config(spec, folder))["seq2seq"]
    assert seq2seq == {"dropout": 0.2, "codebook_size": 256, "codebook_layers": 3}


def test_recommender_without_a_sid_source_config_is_an_error_and_writes_nothing(recommender_mocks, tmp_path):
    # a guessed vocabulary trains silently with the wrong shape; the own folder's config must not stand in
    folder, _ = recommender_mocks
    source = tmp_path / "A-rqvae" / "trial_0003"
    spec = dataclasses.replace(SPEC, quantizer_overrides={}, semids_from=str(source))
    with pytest.raises(FileNotFoundError) as excinfo:
        stages.recommender_config(spec, folder)
    assert str(excinfo.value) == f"the SID source has no quantizer config: {source / 'configs' / 'quantizer.yaml'}"
    assert not (folder / "configs" / "recommender.yaml").exists()


def test_a_rerun_is_grouped_by_its_study(recommender_mocks, source_trial):
    # a Phase B confirmation lies next to its trial, so the candidate's seeds share the study's group and its trial
    # number; the phase tag tells confirmation from search runs
    folder, _ = recommender_mocks
    rerun = folder.parent.parent / "B-rqvae" / "trial_0001_seed7"

    expected = _expected_recommender_config(rerun, "recommender.json")
    expected["general"].update(wandb_group="B-rqvae", wandb_run_name="B-rqvae-trial_0001_seed7",
                               wandb_tags=["confirm", "rqvae"])

    spec = dataclasses.replace(SPEC, phase="confirm", quantizer_overrides={}, semids_from=source_trial)

    assert _load(stages.recommender_config(spec, rerun)) == expected


def test_test_evaluates_the_best_checkpoint_with_the_trained_config(recommender_mocks):
    # the model is tested exactly as it was trained; only the meta file differs
    folder, mocks = recommender_mocks
    stages.test(SPEC_TESTED, folder, _recommender(SPEC_TESTED, folder))
    assert mocks["test"].call_args_list == [call(str(folder / "configs" / "test.yaml"), str(folder / "semids.pt"),
                                                 model_path=f"{folder}/checkpoints/recommender_best.pt")]
    assert _load(folder / "configs" / "test.yaml") == _expected_recommender_config(folder, "test.json", save_model=True)


def test_test_with_semids_from_reads_the_source_trials_semids(recommender_mocks, source_trial):
    # a recommender-only rerun is tested on the SIDs it was trained on
    folder, mocks = recommender_mocks
    spec = dataclasses.replace(SPEC_TESTED, quantizer_overrides={}, semids_from=source_trial)
    stages.test(spec, folder, _recommender(spec, folder))
    assert mocks["test"].call_args_list == [call(str(folder / "configs" / "test.yaml"), f"{source_trial}/semids.pt",
                                                 model_path=f"{folder}/checkpoints/recommender_best.pt")]


# ---- run_trial (the stage functions mocked except recommender_config) ------------------------------------------

RUN_SPEC = stages.TrialSpec(dataset="toys", quantizer="rqvae", phase="A", quantizer_overrides={"model.beta": 0.25},
                            recommender_overrides={}, seed=42, semids_from=None, run_test=False)
RUN_SPEC_B = dataclasses.replace(RUN_SPEC, phase="B", quantizer_overrides={}, semids_from=SOURCE_TRIAL)
OVERFLOW = "Collision overflow! Max depth 2 exceeds limit 2."

# resolved for real by recommender_config, so run_trial reads the checkpoint metric as in a run
RUN_BASE_YAML = """\
seq2seq:
  checkpoint_metric:
    metric: ndcg
    k: 10
general:
  seed: 0
"""


def _record(step, ndcg, best_ndcg):
    # as the trainer sends it: the checkpoint metric ndcg@10 with its best so far
    return {"epoch": step // 68, "global_step": step, "recall@10": 0.0, "ndcg@10": ndcg, "best_ndcg@10": best_ndcg}


# The peak is neither first nor last:
# | step | ndcg@10 | best_ndcg@10 |
# |------|---------|--------------|
# | 68   | 0.30    | 0.30         |
# | 136  | 0.45    | 0.45         |
# | 204  | 0.40    | 0.45         |
CURVE = [_record(68, 0.30, 0.30), _record(136, 0.45, 0.45), _record(204, 0.40, 0.45)]


def _recommender_sending(records):
    def recommender(spec, folder, config, on_validation):
        for record in records:
            on_validation(record)
        return Path(folder) / "checkpoints" / "recommender_best.pt"
    return recommender


@pytest.fixture
def base(tmp_path):
    path = tmp_path / "recommender_base.yaml"
    path.write_text(RUN_BASE_YAML)
    return path


@pytest.fixture
def mocks(base, monkeypatch):
    """Mocks the stages except recommender_config; the recommender sends CURVE."""
    monkeypatch.setattr(stages, "config_parts", lambda dataset, quantizer: ([Path("unused.yaml")], [base]))
    # the quantizer stage is mocked, so no quantizer config exists to read the SID shape from
    monkeypatch.setattr(stages, "_sid_shape", lambda spec, folder: {"seq2seq.codebook_size": 256,
                                                                     "seq2seq.codebook_layers": 3})
    found = {"quantizer": Mock(), "recommender": Mock(side_effect=_recommender_sending(CURVE)), "test": Mock()}
    for name, mock in found.items():
        monkeypatch.setattr(stages, name, mock)
    return found


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "A-rqvae" / "trial_0007"


@pytest.fixture
def study():
    return optuna.create_study(direction="maximize")


def test_a_complete_run_is_worth_the_best_validation_value(mocks, folder, study):
    # not the last value 0.40
    assert stages.run_trial(RUN_SPEC, folder, study.ask()) == 0.45


def test_the_trial_gets_the_current_value_at_each_step(mocks, folder, study):
    stages.run_trial(RUN_SPEC, folder, study.ask())

    assert study.trials[0].intermediate_values == {68: 0.30, 136: 0.45, 204: 0.40}


def test_the_value_and_curve_use_the_checkpoint_metric_of_the_config(mocks, base, folder, study):
    # selected on recall@10 by the config; ndcg@10 peaks elsewhere, so reading it would give 0.35:
    # | step | recall@10 | ndcg@10 | best_recall@10 |
    # |------|-----------|---------|----------------|
    # | 68   | 0.6       | 0.30    | 0.6            |
    # | 136  | 0.5       | 0.35    | 0.6            |
    base.write_text(RUN_BASE_YAML.replace("metric: ndcg", "metric: recall"))
    mocks["recommender"].side_effect = _recommender_sending([
        {"epoch": 1, "global_step": 68, "recall@10": 0.6, "ndcg@10": 0.30, "best_recall@10": 0.6},
        {"epoch": 2, "global_step": 136, "recall@10": 0.5, "ndcg@10": 0.35, "best_recall@10": 0.6}])

    assert stages.run_trial(RUN_SPEC, folder, study.ask()) == 0.6
    assert study.trials[0].intermediate_values == {68: 0.6, 136: 0.5}


def test_the_value_is_the_trainers_best_checkpoint_value(mocks, folder, study):
    # a resumed run: the best checkpoint is from before the resume, above every value of this run
    # | step | ndcg@10 | best_ndcg@10 |
    # |------|---------|--------------|
    # | 68   | 0.20    | 0.50         |
    # | 136  | 0.30    | 0.50         |
    mocks["recommender"].side_effect = _recommender_sending([_record(68, 0.20, 0.50), _record(136, 0.30, 0.50)])

    assert stages.run_trial(RUN_SPEC, folder, study.ask()) == 0.50


def test_the_run_is_never_stopped_even_under_a_pruner(mocks, folder):
    pruner = Mock(spec=optuna.pruners.BasePruner)
    pruner.prune.return_value = True  # would stop every run if asked
    study = optuna.create_study(direction="maximize", pruner=pruner)
    answers = []

    def recommender(spec, folder, config, on_validation):
        answers.extend(on_validation(record) for record in CURVE)
        return Path(folder) / "checkpoints" / "recommender_best.pt"
    mocks["recommender"].side_effect = recommender

    stages.run_trial(RUN_SPEC, folder, study.ask())

    assert answers == [False, False, False]


def test_a_fixed_trial_takes_the_same_path(mocks, folder):
    # a rerun: no study, the report is a no-op
    assert stages.run_trial(RUN_SPEC, folder, optuna.trial.FixedTrial({})) == 0.45


def test_a_collision_overflow_prunes_the_trial_and_marks_it_infeasible(mocks, folder, study):
    mocks["quantizer"].side_effect = CollisionOverflowError(OVERFLOW)

    with pytest.raises(optuna.TrialPruned) as raised:
        stages.run_trial(RUN_SPEC, folder, study.ask())

    # Optuna logs the message of a pruned trial, so depth and limit stay visible
    assert str(raised.value) == OVERFLOW
    assert study.trials[0].user_attrs == {"infeasible": True}
    mocks["recommender"].assert_not_called()


def test_the_infeasible_mark_comes_from_the_error_type_not_its_message(mocks, folder, study):
    error = RuntimeError(OVERFLOW)
    mocks["quantizer"].side_effect = error

    with pytest.raises(RuntimeError) as raised:
        stages.run_trial(RUN_SPEC, folder, study.ask())

    assert raised.value is error
    assert study.trials[0].user_attrs == {}


@pytest.mark.parametrize("stage", ["quantizer", "recommender"])
def test_a_crash_propagates_unchanged(mocks, folder, study, stage):
    error = RuntimeError("boom")
    mocks[stage].side_effect = error

    with pytest.raises(RuntimeError) as raised:
        stages.run_trial(RUN_SPEC, folder, study.ask())

    # Optuna's catch sets FAIL, which does not count toward the budget
    assert raised.value is error
    assert study.trials[0].user_attrs == {}


def test_a_run_without_validation_records_is_an_error(mocks, folder, study):
    mocks["recommender"].side_effect = _recommender_sending([])

    with pytest.raises(ValueError) as raised:
        stages.run_trial(RUN_SPEC, folder, study.ask())

    # not infeasible: Optuna's catch sets FAIL
    assert str(raised.value) == "no validation records"
    assert study.trials[0].user_attrs == {}


def test_a_run_without_a_value_is_not_tested(mocks, folder, study):
    mocks["recommender"].side_effect = _recommender_sending([])

    with pytest.raises(ValueError):
        stages.run_trial(dataclasses.replace(RUN_SPEC, run_test=True), folder, study.ask())

    mocks["test"].assert_not_called()


def test_semids_from_skips_the_quantizer(mocks, folder, study):
    stages.run_trial(RUN_SPEC_B, folder, study.ask())

    mocks["quantizer"].assert_not_called()


def test_run_test_tests_the_best_checkpoint_once(mocks, folder, study):
    spec = dataclasses.replace(RUN_SPEC, run_test=True)
    stages.run_trial(spec, folder, study.ask())

    mocks["test"].assert_called_once_with(spec, folder, folder / "checkpoints" / "recommender_best.pt")


def test_without_run_test_nothing_is_tested(mocks, folder, study):
    stages.run_trial(RUN_SPEC, folder, study.ask())

    mocks["test"].assert_not_called()


def test_a_used_folder_fails_before_any_stage(mocks, folder, study):
    folder.mkdir(parents=True)
    (folder / "semids.pt").write_text("an earlier trial's SIDs")

    with pytest.raises(FileExistsError) as raised:
        stages.run_trial(RUN_SPEC, folder, study.ask())

    assert raised.value.filename == str(folder)
    assert (folder / "semids.pt").read_text() == "an earlier trial's SIDs"
    mocks["quantizer"].assert_not_called()
    mocks["recommender"].assert_not_called()


def test_run_trial_leaves_only_what_the_stages_write(mocks, folder, study):
    # the stages are mocked except recommender_config, which writes the resolved recommender config
    stages.run_trial(RUN_SPEC, folder, study.ask())

    assert sorted(str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()) == \
        ["configs/recommender.yaml"]


# KuaiRec has no old per-dataset configs; its search configs are Onion's with these differences (onion, kuairec).
KUAIREC_DATASET_DIFF = {("data", "dataset"): ("music4all_onion", "kuairec"),
                        ("general", "wandb_project_quantizer"): ("mt-onion-quantizer", "mt-kuairec-quantizer")}


def _diff(onion, kuairec):
    """{(section, key): (onion value, kuairec value)} for every key whose value differs or exists in one only."""
    keys = {(section, key) for config in (onion, kuairec) for section in config for key in config[section]}
    value = lambda config, section, key: config.get(section, {}).get(key, "MISSING")
    return {k: (value(onion, *k), value(kuairec, *k)) for k in keys if value(onion, *k) != value(kuairec, *k)}


@pytest.mark.parametrize("quantizer", ["rqvae", "rqkmeans", "fsq", "rfsq"])
def test_kuairec_quantizer_config_is_onions_up_to_dataset_and_wandb_project(quantizer, tmp_path):
    # every Stage-1 setting stays the searched default of the other datasets
    onion = _merged(stages.config_parts("music4all_onion", quantizer)[0], tmp_path)
    kuairec = _merged(stages.config_parts("kuairec", quantizer)[0], tmp_path)
    assert _diff(onion, kuairec) == KUAIREC_DATASET_DIFF


def test_kuairec_recommender_config_is_onions_up_to_dataset_budget_and_wandb_projects(tmp_path):
    # 100k steps at 28 steps per epoch (7,154 train rows / 256); an evaluation delay of 10,220 >= 10,200 steps
    onion = _merged(stages.config_parts("music4all_onion", "rqvae")[1], tmp_path)
    kuairec = _merged(stages.config_parts("kuairec", "rqvae")[1], tmp_path)
    assert _diff(onion, kuairec) == {
        **KUAIREC_DATASET_DIFF,
        ("seq2seq", "num_epochs"): (1961, 3572),
        ("seq2seq", "eval_delay_epochs"): (200, 365),
        ("general", "wandb_project_recommender"): ("mt-onion-recommender", "mt-kuairec-recommender")}


# ---- the SASRec baseline (the repo's search configs; training and testing mocked) ------------------------------

SASREC_SPEC = stages.TrialSpec(dataset="toys", quantizer="sasrec", phase="S", quantizer_overrides={},
                               recommender_overrides={"sasrec.hidden_dim": 128}, seed=7, semids_from=None,
                               run_test=False)
# The SID models' epochs on each dataset (config/search/recommender/<dataset>.yaml), 100k steps there
SID_EPOCHS = {"toys": 1471, "music4all_onion": 1961, "kuairec": 3572}


@pytest.fixture
def sasrec_mocks(tmp_path):
    """Mocks the SASRec and seq2seq trainers and the SASRec tester; returns (folder, mocks)."""
    folder = tmp_path / "S-sasrec" / "trial_0003"
    with patch.object(stages.train_sasrec, "run_training", side_effect=_writes_recommender_meta) as train, \
            patch.object(stages.train_seq2seq, "run_training") as seq2seq, \
            patch.object(stages.test_sasrec, "run_testing") as test:
        yield folder, {"train": train, "seq2seq": seq2seq, "test": test}


@pytest.mark.parametrize("dataset", DATASETS)
def test_no_sasrec_config_part_sets_a_driver_key_or_the_epochs(dataset, tmp_path):
    # the driver sets these; a value in a part would be a second place for the budget
    keys = _leaf_keys(_merged(stages.config_parts(dataset, "sasrec")[1], tmp_path))
    assert [key for key in keys if key in (*stages.DRIVER_KEYS, "sasrec.num_epochs")] == []


def test_sasrec_config_is_its_parts_plus_epochs_overrides_and_driver_keys(sasrec_mocks, tmp_path):
    # | key                    | value                                                               |
    # |------------------------|---------------------------------------------------------------------|
    # | sasrec.*               | config/search/recommender/sasrec.yaml (the paper's optimizer values) |
    # | sasrec.hidden_dim      | 128 (override; the part's 64 is the search's reference point)        |
    # | sasrec.num_epochs      | 1471 (Toys' SID epochs; no part sets it)                             |
    # | general.* (driver)     | as for TIGER, without the SID vocabulary and levels                  |
    folder, _ = sasrec_mocks
    shared = _merged([SEARCH / "general.yaml", SEARCH / "data/toys.yaml"], tmp_path)
    expected = {
        "data": shared["data"],
        "sasrec": {"hidden_dim": 128, "num_blocks": 2, "num_heads": 1, "dropout": 0.5, "learning_rate": 0.001,
                   "batch_size": 128, "max_history_len": 20, "eval_epoch_interval": 5, "checkpoint_metric": {"metric": "ndcg", "k": 10},
                   "num_workers": 4, "num_epochs": 1471},
        "general": {**shared["general"], "save_model": False, "seed": 7,
                    "meta_json": f"{folder}/meta/recommender.json", "run_name": "recommender",
                    "recommender_model_dir": f"{folder}/checkpoints", "wandb_dir": f"{folder}/wandb",
                    "wandb_project": "sid-search-toys-recommender", "wandb_group": "S-sasrec",
                    "wandb_run_name": "S-sasrec-trial_0003", "wandb_tags": ["S", "sasrec"]},
    }
    assert _load(stages.recommender_config(SASREC_SPEC, folder)) == expected


@pytest.mark.parametrize("dataset", DATASETS)
def test_sasrec_sees_the_input_window_of_the_sid_models(dataset, tmp_path):
    # both read <section>.max_history_len; a window changed in one part only would make them differ
    sid = _merged(stages.config_parts(dataset, "rqvae")[1], tmp_path)
    sasrec = _merged(stages.config_parts(dataset, "sasrec")[1], tmp_path)
    assert sasrec["sasrec"]["max_history_len"] == sid["seq2seq"]["max_history_len"]


@pytest.mark.parametrize("dataset", DATASETS)
def test_sasrec_trains_the_sid_models_epochs_of_its_dataset(sasrec_mocks, dataset):
    # one epoch is one draw per training user in both, so SASRec sees as many examples as a SID model
    folder, _ = sasrec_mocks
    spec = dataclasses.replace(SASREC_SPEC, dataset=dataset)
    assert _load(stages.recommender_config(spec, folder))["sasrec"]["num_epochs"] == SID_EPOCHS[dataset]


def test_the_epochs_of_a_sasrec_final_override_the_search_epochs(sasrec_mocks):
    # the driver doubles them for a final run (2942 = 2 x 1471), as for the SID models
    folder, _ = sasrec_mocks
    spec = dataclasses.replace(SASREC_SPEC, phase="final", recommender_overrides={"sasrec.num_epochs": 2942})
    assert _load(stages.recommender_config(spec, folder))["sasrec"]["num_epochs"] == 2942


def test_sasrec_trains_on_item_ids_with_the_callback(sasrec_mocks):
    # no SIDs: the SASRec trainer gets the config only
    folder, mocks = sasrec_mocks
    stages.recommender(SASREC_SPEC, folder, stages.recommender_config(SASREC_SPEC, folder), _on_validation)
    assert mocks["train"].call_args_list == [call(str(folder / "configs" / "recommender.yaml"),
                                                  on_validation=_on_validation)]
    mocks["seq2seq"].assert_not_called()


def test_a_sasrec_final_is_tested_with_the_trained_config_and_its_own_meta_file(sasrec_mocks):
    # aggregate.py reads meta/test.json
    folder, mocks = sasrec_mocks
    spec = dataclasses.replace(SASREC_SPEC, run_test=True)
    config = stages.recommender_config(spec, folder)
    stages.test(spec, folder, stages.recommender(spec, folder, config, _on_validation))
    assert mocks["test"].call_args_list == [call(str(folder / "configs" / "test.yaml"),
                                                 f"{folder}/checkpoints/recommender_best.pt")]
    assert _load(folder / "configs" / "test.yaml") == \
        {**_load(config), "general": {**_load(config)["general"], "meta_json": f"{folder}/meta/test.json"}}


@pytest.fixture
def sasrec_trial_mocks(monkeypatch):
    """Mocks the stages except recommender_config, which resolves the real SASRec config; the recommender sends CURVE."""
    found = {"quantizer": Mock(), "recommender": Mock(side_effect=_recommender_sending(CURVE)), "test": Mock()}
    for name, mock in found.items():
        monkeypatch.setattr(stages, name, mock)
    return found


def test_a_sasrec_trial_is_worth_its_best_validation_value(sasrec_trial_mocks, tmp_path, study):
    # the SASRec config has no seq2seq section, so a metric read from there would fail
    assert stages.run_trial(SASREC_SPEC, tmp_path / "S-sasrec" / "trial_0003", study.ask()) == 0.45


def test_a_sasrec_trial_fits_no_quantizer(sasrec_trial_mocks, tmp_path, study):
    stages.run_trial(SASREC_SPEC, tmp_path / "S-sasrec" / "trial_0003", study.ask())
    sasrec_trial_mocks["quantizer"].assert_not_called()

