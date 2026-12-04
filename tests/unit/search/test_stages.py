"""
Tests for search/stages.py: each stage gets its merged config parts plus the spec's overrides plus the driver's keys
(seed, paths, compile, W&B names) of that stage, the recommender and the test read the right SIDs, the stage
functions are called with those configs, the recommender gets the vocabulary, levels and saving rule the driver
derives from the run, and a stage that leaves no meta file is an error. The stage functions are
mocked; each mock writes the meta file the real function writes to general.meta_json.
"""
import dataclasses
import json
from pathlib import Path
from unittest.mock import call, patch

import pytest
from omegaconf import OmegaConf

from search import stages
from search.config_io import write_resolved_config
from search.spec import TrialSpec

# Quantizer base used for every quantizer in these tests (patched in as its only config part):
# | key                | base  | after quantizer() with SPEC and compile=False                       |
# |--------------------|-------|---------------------------------------------------------------------|
# | model.beta         | 6.0   | 0.25 (spec override)                                                |
# | general.seed       | 10    | 42 (quantizer_seed; recommender_seed is 7, so a swap shows)         |
# | general.use_wandb  | False | False (not a driver key, kept)                                      |
# | general.compile    | -     | False (the worker's choice per card)                                |
# | general.model_path | -     | <f>/checkpoints/quantizer.pt (inside the trial folder)              |
# | general.meta_json  | -     | <f>/meta/quantizer.json (generate: meta/generate.json)              |
# | general.wandb_dir  | -     | <f>/wandb                                                           |
# | general.wandb_*    | -     | project sid-search-toys-quantizer, group A-rqvae (the study folder), |
# |                    |       | name A-rqvae-trial_0007, tags [A, rqvae, eager]                     |
QUANTIZER_BASE_YAML = """\
model:
  beta: 6.0
general:
  seed: 10
  use_wandb: false
"""

SPEC = TrialSpec(
    dataset="toys", quantizer="rqvae", phase="A",
    quantizer_overrides={"model.beta": 0.25}, recommender_overrides={"seq2seq.dropout": 0.2},
    quantizer_seed=42, recommender_seed=7, semids_from=None, run_test=False,
    source={"study": "toys.A.rqvae", "trial_number": 7, "retry_of": None},
)
# Recommender base (patched in as its only config part):
# | key                           | base  | after recommender_config() with SPEC and compile=False           |
# |-------------------------------|-------|-------------------------------------------------------------------|
# | seq2seq.dropout               | 0.1   | 0.2 (spec override)                                               |
# | general.seed                  | 10    | 7 (recommender_seed)                                              |
# | general.compile               | True  | False (the card's choice wins over the base)                      |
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
SOURCE_TRIAL = "/search/toys/A-rqvae/trial_0003"  # a name only: the quantizer stage never reads the folder
# model block of the SID source's configs/quantizer.yaml unless a test sets another (RQ-VAE style)
SOURCE_MODEL = {"codebook_size": 256, "codebook_layers": 3}
TEST_META = {"metrics": {"ndcg@10": 0.02}}

QUANTIZER_META = {"model_path": "quantizer.pt", "wandb_run_id": None, "wandb_run_url": None}
GENERATE_META = {"collision_rate": 0.01}

def _writes_meta(meta):
    """Side effect of a mocked stage function: write `meta` to the config's general.meta_json, as the real one does."""
    def side_effect(config_path, *args, **kwargs):
        path = Path(OmegaConf.load(config_path).general.meta_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta))
    return side_effect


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
    with patch.object(stages.train_quantizer, "run_training", side_effect=_writes_meta(QUANTIZER_META)) as quantizer, \
            patch.object(stages.train_rqkmeans, "run_training", side_effect=_writes_meta(QUANTIZER_META)) as rqkmeans, \
            patch.object(stages.generate_semids, "run_generation", side_effect=_writes_meta(GENERATE_META)) as generate:
        yield tmp_path / "A-rqvae" / "trial_0007", {"train": quantizer, "rqkmeans": rqkmeans, "generate": generate}


def _expected_quantizer_config(folder, meta_name):
    return {
        "model": {"beta": 0.25},
        "general": {"seed": 42, "use_wandb": False, "model_path": f"{folder}/checkpoints/quantizer.pt",
                    "meta_json": f"{folder}/meta/{meta_name}", "wandb_dir": f"{folder}/wandb", "compile": False,
                    "wandb_project": "sid-search-toys-quantizer", "wandb_group": "A-rqvae",
                    "wandb_run_name": "A-rqvae-trial_0007", "wandb_tags": ["A", "rqvae", "eager"]},
    }


# ---- config parts ---------------------------------------------------------------------------------------------

SEARCH = stages.SEARCH_CONFIGS
PAIRS = [(dataset, quantizer) for dataset in ("toys", "music4all_onion")
         for quantizer in ("rqvae", "rqkmeans", "fsq", "rfsq")]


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


@pytest.mark.parametrize("dataset, quantizer", PAIRS)
def test_every_config_part_exists(dataset, quantizer):
    quantizer_parts, recommender_parts = stages.config_parts(dataset, quantizer)
    assert [part for part in quantizer_parts + recommender_parts if not part.is_file()] == []


@pytest.mark.parametrize("dataset, quantizer", [("toys", "sasrec"), ("beauty", "rqvae")])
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
# | rqkmeans           | general.use_wandb               | -   | True                | shared part; unread       |
# | rqkmeans           | general.wandb_log_artifacts     | -   | False               | shared part; unread       |
# | rqkmeans           | general.wandb_entity            | -   | the W&B entity      | shared part; unread       |
# | rqkmeans           | general.wandb_project_quantizer | -   | mt-<data>-quantizer | shared part; unread       |
# | recommender (Toys) | general.wandb_project_quantizer | -   | mt-amazon-quantizer | = train_seq2seq's default |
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
    config = OmegaConf.load(stages.REPO_ROOT / "config" / path)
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
    added = {}
    if quantizer == "rqkmeans":
        added = {**W_AND_B, "general.wandb_project_quantizer": QUANTIZER_PROJECT[dataset]}
    expected = _old_config(old_path, {**defaults, **DECIDED.get(quantizer, {}), **added})
    assert _merged(stages.config_parts(dataset, quantizer)[0], tmp_path) == expected


@pytest.mark.parametrize("dataset, quantizer", PAIRS)
def test_search_recommender_config_is_the_old_reference_up_to_the_named_differences(dataset, quantizer, tmp_path):
    _, _, old_path = OLD_CONFIGS[(dataset, quantizer)]
    expected = _old_config(old_path, {"general.wandb_project_quantizer": QUANTIZER_PROJECT[dataset]})
    assert _merged(stages.config_parts(dataset, quantizer)[1], tmp_path) == expected

# ---- quantizer stage ------------------------------------------------------------------------------------------

def test_neural_quantizer_trains_on_base_plus_overrides_plus_driver_keys(quantizer_mocks):
    folder, mocks = quantizer_mocks
    stages.quantizer(SPEC, folder, compile=False)
    assert mocks["train"].call_args_list == [call(str(folder / "configs" / "quantizer.yaml"))]
    assert _load(folder / "configs" / "quantizer.yaml") == _expected_quantizer_config(folder, "quantizer.json")


def test_generate_uses_the_training_config_with_its_own_meta_file(quantizer_mocks):
    # the SIDs must come from the config the quantizer was trained with
    folder, mocks = quantizer_mocks
    stages.quantizer(SPEC, folder, compile=False)
    assert mocks["generate"].call_args_list == [call(str(folder / "configs" / "generate.yaml"),
                                                     model_path=str(folder / "checkpoints" / "quantizer.pt"),
                                                     output_path=str(folder / "semids.pt"))]
    assert _load(folder / "configs" / "generate.yaml") == _expected_quantizer_config(folder, "generate.json")


def test_neural_quantizer_returns_the_semids_path_and_both_metas(quantizer_mocks):
    folder, _ = quantizer_mocks
    result = stages.quantizer(SPEC, folder, compile=False)
    assert result == stages.QuantizerResult(folder / "semids.pt", QUANTIZER_META, GENERATE_META)


def test_rqkmeans_writes_its_semids_while_fitting_and_skips_generate(quantizer_mocks):
    folder, mocks = quantizer_mocks
    stages.quantizer(dataclasses.replace(SPEC, quantizer="rqkmeans"), folder, compile=False)
    expected = _expected_quantizer_config(folder, "quantizer.json")
    expected["general"]["output_path"] = f"{folder}/semids.pt"
    expected["general"]["save_model"] = True  # train_rqkmeans requires the key
    expected["general"]["wandb_tags"] = ["A", "rqkmeans", "eager"]  # the tag follows the spec
    assert mocks["rqkmeans"].call_args_list == [call(str(folder / "configs" / "quantizer.yaml"))]
    assert _load(folder / "configs" / "quantizer.yaml") == expected
    assert mocks["generate"].call_count == 0


def test_rqkmeans_quantizer_has_no_generate_meta(quantizer_mocks):
    # None in trial.json marks a stage that never ran, unlike an empty meta
    folder, _ = quantizer_mocks
    result = stages.quantizer(dataclasses.replace(SPEC, quantizer="rqkmeans"), folder, compile=False)
    assert result == stages.QuantizerResult(folder / "semids.pt", QUANTIZER_META, None)


def test_quantizer_with_semids_from_is_rejected(quantizer_mocks):
    # Phase B and recommender-only reruns reuse a trial's SIDs and must never fit new ones
    folder, mocks = quantizer_mocks
    spec = dataclasses.replace(SPEC, quantizer_overrides={}, semids_from=SOURCE_TRIAL)
    with pytest.raises(ValueError) as excinfo:
        stages.quantizer(spec, folder, compile=False)
    assert str(excinfo.value) == f"the quantizer stage does not run when semids_from is set ({SOURCE_TRIAL})"
    assert [m.call_count for m in mocks.values()] == [0, 0, 0]


def test_quantizer_override_of_a_driver_key_is_rejected(quantizer_mocks):
    # the driver would overwrite it, so trial.json would state a seed that never ran
    folder, mocks = quantizer_mocks
    with pytest.raises(ValueError) as excinfo:
        stages.quantizer(dataclasses.replace(SPEC, quantizer_overrides={"general.seed": 1}), folder, compile=False)
    assert str(excinfo.value) == "quantizer_overrides must not set driver keys: ['general.seed']"
    assert [m.call_count for m in mocks.values()] == [0, 0, 0]


@pytest.mark.parametrize("silent, meta_name", [("train", "quantizer.json"), ("generate", "generate.json")])
def test_a_quantizer_stage_call_that_writes_no_meta_is_an_error(quantizer_mocks, silent, meta_name):
    # a stage without its meta must not count as done
    folder, mocks = quantizer_mocks
    mocks[silent].side_effect = None
    with pytest.raises(RuntimeError) as excinfo:
        stages.quantizer(SPEC, folder, compile=False)
    assert str(excinfo.value) == f"the stage finished without writing its meta file {folder / 'meta' / meta_name}"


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
    return stages.recommender(spec, folder, stages.recommender_config(spec, folder, compile=False), _on_validation)


@pytest.fixture
def recommender_mocks(tmp_path, monkeypatch):
    """Patches the recommender config parts to one small YAML, mocks training and testing; returns (folder, mocks)."""
    base = tmp_path / "recommender_base.yaml"
    base.write_text(RECOMMENDER_BASE_YAML)
    monkeypatch.setattr(stages, "config_parts", lambda dataset, quantizer: ([Path("unused.yaml")], [base]))
    folder = tmp_path / "A-rqvae" / "trial_0007"
    _write_quantizer_config(folder)  # the quantizer stage ran before: its config names the SIDs' shape
    with patch.object(stages.train_seq2seq, "run_training", side_effect=_writes_recommender_meta) as train, \
            patch.object(stages.test_seq2seq, "run_testing", side_effect=_writes_meta(TEST_META)) as test:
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
        "general": {"seed": 7, "compile": False, "use_wandb": False, "meta_json": f"{folder}/meta/{meta_name}",
                    "save_model": save_model,
                    "run_name": "recommender", "recommender_model_dir": f"{folder}/checkpoints",
                    "wandb_dir": f"{folder}/wandb", "wandb_project": "sid-search-toys-recommender",
                    "wandb_group": "A-rqvae", "wandb_run_name": "A-rqvae-trial_0007",
                    "wandb_tags": ["A", "rqvae", "eager"]},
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
    assert _load(stages.recommender_config(spec, folder, compile=False)) == _expected_recommender_config(
        folder, "recommender.json", save_model=run_test)


def test_untested_recommender_returns_no_checkpoint(recommender_mocks):
    # the meta still names best_model_path, but no file was written there
    folder, _ = recommender_mocks
    result = _recommender(SPEC, folder)
    assert result == stages.RecommenderResult(None, {"recommender_run_name": "recommender",
                                                     "best_model_path": f"{folder}/checkpoints/recommender_best.pt"})


def test_tested_recommender_returns_the_best_checkpoint_named_in_the_recommender_meta(recommender_mocks):
    folder, _ = recommender_mocks
    result = _recommender(SPEC_TESTED, folder)
    best = f"{folder}/checkpoints/recommender_best.pt"
    assert result == stages.RecommenderResult(Path(best), {"recommender_run_name": "recommender",
                                                           "best_model_path": best})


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
    seq2seq = _load(stages.recommender_config(SPEC, folder, compile=False))["seq2seq"]
    assert seq2seq == {"dropout": 0.2, "codebook_size": codes, "codebook_layers": 3}


def test_recommender_levels_are_the_levels_of_the_sid_sources_quantizer(recommender_mocks):
    # the L ablation changes the levels in Stage 1 only; train_seq2seq would default to 3 silently
    folder, _ = recommender_mocks
    _write_quantizer_config(folder, {"codebook_size": 256, "codebook_layers": 4})
    seq2seq = _load(stages.recommender_config(SPEC, folder, compile=False))["seq2seq"]
    assert seq2seq == {"dropout": 0.2, "codebook_size": 256, "codebook_layers": 4}


def test_recommender_shape_comes_from_the_semids_from_trial_not_from_its_own_folder(recommender_mocks, tmp_path):
    # Phase B and Stage-2 reruns train on another trial's SIDs; their own folder holds no quantizer config
    folder = tmp_path / "rerun" / "seed_7"
    source = tmp_path / "A-fsq" / "trial_0003"
    # 2^8 = 256 codes per level and 3 levels, both read from the source trial
    _write_quantizer_config(source, {"level_list": [2, 2, 2, 2, 2, 2, 2, 2], "codebook_layers": 3})
    spec = dataclasses.replace(SPEC, quantizer_overrides={}, semids_from=str(source))
    seq2seq = _load(stages.recommender_config(spec, folder, compile=False))["seq2seq"]
    assert seq2seq == {"dropout": 0.2, "codebook_size": 256, "codebook_layers": 3}


def test_recommender_without_a_sid_source_config_is_an_error_and_writes_nothing(recommender_mocks, tmp_path):
    # a guessed vocabulary trains silently with the wrong shape; the own folder's config must not stand in
    folder, _ = recommender_mocks
    source = tmp_path / "A-rqvae" / "trial_0003"
    spec = dataclasses.replace(SPEC, quantizer_overrides={}, semids_from=str(source))
    with pytest.raises(FileNotFoundError) as excinfo:
        stages.recommender_config(spec, folder, compile=False)
    assert str(excinfo.value) == f"the SID source has no quantizer config: {source / 'configs' / 'quantizer.yaml'}"
    assert not (folder / "configs" / "recommender.yaml").exists()


def test_recommender_override_of_a_driver_key_is_rejected(recommender_mocks):
    # the driver would overwrite it, so trial.json would state a seed that never ran
    folder, mocks = recommender_mocks
    spec = dataclasses.replace(SPEC, recommender_overrides={"general.seed": 1})
    with pytest.raises(ValueError) as excinfo:
        _recommender(spec, folder)
    assert str(excinfo.value) == "recommender_overrides must not set driver keys: ['general.seed']"
    assert [m.call_count for m in mocks.values()] == [0, 0]


def test_a_compiled_recommender_is_tagged_compile(recommender_mocks):
    folder, _ = recommender_mocks
    expected = _expected_recommender_config(folder, "recommender.json")
    expected["general"].update(compile=True, wandb_tags=["A", "rqvae", "compile"])

    assert _load(stages.recommender_config(SPEC, folder, compile=True)) == expected


def test_a_rerun_is_grouped_by_its_source_trial(recommender_mocks, source_trial):
    # the seeds of one candidate stand together in W&B; the phase tag tells confirmation from final runs
    folder, _ = recommender_mocks
    rerun = folder.parent.parent / "rerun" / "A-rqvae-t0007" / "seed_7"

    expected = _expected_recommender_config(rerun, "recommender.json")
    expected["general"].update(wandb_group="A-rqvae-t0007", wandb_run_name="A-rqvae-t0007-seed_7",
                               wandb_tags=["confirm", "rqvae", "eager"])

    spec = dataclasses.replace(SPEC, phase="confirm", quantizer_overrides={}, semids_from=source_trial)

    assert _load(stages.recommender_config(spec, rerun, compile=False)) == expected


@pytest.mark.parametrize("key", ["general.wandb_group", "general.wandb_run_name", "general.wandb_tags",
                                 "general.wandb_project", "general.save_model", "seq2seq.codebook_size",
                                 "seq2seq.codebook_layers"])
def test_recommender_override_of_a_derived_key_is_rejected(recommender_mocks, key):
    # the driver names the run and derives its shape and saving rule; trial.json must not state others than ran
    folder, _ = recommender_mocks
    with pytest.raises(ValueError) as excinfo:
        stages.recommender_config(dataclasses.replace(SPEC, recommender_overrides={key: "x"}), folder, compile=False)
    assert str(excinfo.value) == f"recommender_overrides must not set driver keys: ['{key}']"


@pytest.mark.parametrize("overrides, named", [
    ({"seq2seq.checkpoint_metric.k": 5}, "['seq2seq.checkpoint_metric.k']"),
    ({"seq2seq.checkpoint_metric": {"metric": "recall", "k": 10}}, "['seq2seq.checkpoint_metric']"),
    # a section above the metric would be merged into the config and change it as well
    ({"seq2seq": {"checkpoint_metric": {"metric": "recall", "k": 5}}}, "['seq2seq']"),
])
def test_recommender_override_of_the_checkpoint_metric_is_rejected(recommender_mocks, overrides, named):
    # the objective is validation NDCG@10 from the search config; another metric would select checkpoints and
    # report values on another scale than the study's other trials
    folder, _ = recommender_mocks
    with pytest.raises(ValueError) as excinfo:
        stages.recommender_config(dataclasses.replace(SPEC, recommender_overrides=overrides), folder, compile=False)
    assert str(excinfo.value) == f"recommender_overrides must not set the checkpoint metric: {named}"
    assert not (folder / "configs" / "recommender.yaml").exists()


def test_test_evaluates_the_best_checkpoint_with_the_trained_config(recommender_mocks):
    # the model is tested exactly as it was trained; only the meta file differs
    folder, mocks = recommender_mocks
    result = _recommender(SPEC_TESTED, folder)
    stages.test(SPEC_TESTED, folder, result.best_checkpoint)
    assert mocks["test"].call_args_list == [call(str(folder / "configs" / "test.yaml"), str(folder / "semids.pt"),
                                                 model_path=f"{folder}/checkpoints/recommender_best.pt")]
    assert _load(folder / "configs" / "test.yaml") == _expected_recommender_config(folder, "test.json", save_model=True)


def test_test_with_semids_from_reads_the_source_trials_semids(recommender_mocks, source_trial):
    # a recommender-only rerun is tested on the SIDs it was trained on
    folder, mocks = recommender_mocks
    spec = dataclasses.replace(SPEC_TESTED, quantizer_overrides={}, semids_from=source_trial)
    result = _recommender(spec, folder)
    stages.test(spec, folder, result.best_checkpoint)
    assert mocks["test"].call_args_list == [call(str(folder / "configs" / "test.yaml"), f"{source_trial}/semids.pt",
                                                 model_path=f"{folder}/checkpoints/recommender_best.pt")]


def test_test_returns_the_test_meta(recommender_mocks):
    folder, _ = recommender_mocks
    result = _recommender(SPEC_TESTED, folder)
    assert stages.test(SPEC_TESTED, folder, result.best_checkpoint) == TEST_META


def test_recommender_function_that_writes_no_meta_is_an_error(recommender_mocks):
    # a stage without its meta must not count as done
    folder, mocks = recommender_mocks
    mocks["train"].side_effect = None
    with pytest.raises(RuntimeError) as excinfo:
        _recommender(SPEC, folder)
    meta = folder / 'meta' / 'recommender.json'
    assert str(excinfo.value) == f"the stage finished without writing its meta file {meta}"


def test_test_function_that_writes_no_meta_is_an_error(recommender_mocks):
    folder, mocks = recommender_mocks
    result = _recommender(SPEC_TESTED, folder)
    mocks["test"].side_effect = None
    with pytest.raises(RuntimeError) as excinfo:
        stages.test(SPEC_TESTED, folder, result.best_checkpoint)
    assert str(excinfo.value) == f"the stage finished without writing its meta file {folder / 'meta' / 'test.json'}"
