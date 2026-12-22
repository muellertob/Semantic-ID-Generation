"""
Tests for search/spaces.py: each space maps a trial's parameters to the config overrides of its stage, the
distributions are the protocol's, the references are the search-config defaults (Phase B adds the cosine schedule)
and lie in their spaces, Phase B also starts with a size-M model, the RQ-KMeans grid is its space, every override key
exists in the search configs and none is a driver key. The SASRec baseline's space (phase S) is one more TPE study.
"""
import warnings

import optuna
import pytest
from omegaconf import OmegaConf
from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
from optuna.trial import FixedTrial

from data.loader import INPUT_NORMALIZATIONS
from search import spaces
from search.config_io import write_resolved_config
from search.spaces import Overrides, grid, space, start_points
from search.stages import DRIVER_KEYS, config_parts

DATASETS = ("toys", "music4all_onion", "kuairec")
QUANTIZERS = ("rqvae", "rqkmeans", "fsq", "rfsq")
# the six spaces as (phase, quantizer); Phase B is the same for every quantizer
TPE_STUDIES = [("A", "rqvae"), ("A", "fsq"), ("A", "rfsq"), ("B", "rqvae"), ("S", "sasrec")]
# phase S belongs to SASRec alone, and SASRec has no other phase
INVALID_STUDIES = [("confirm", "rqvae"), ("final", "fsq"), ("A", "sasrec"), ("B", "sasrec"), ("S", "rqvae"),
                   ("S", "opq")]

RQVAE_REFERENCE = {"lr": 1e-2, "beta": 0.25, "latent": 32}
FSQ_REFERENCE = {"levels": "8-6-6", "lr": 1e-3, "loss": "l1"}
RFSQ_REFERENCE = {"levels": "8-6-6", "dropout": 0.5, "lr": 1e-3, "loss": "l1"}
RECOMMENDER_REFERENCE = {"lr": 5e-4, "dropout": 0.1, "weight_decay": 1e-6, "size": "S"}
# no reference: a second fixed start, since random trials rarely give size M a low lr, dropout and weight decay at once
SIZE_M_START = {"lr": 3e-4, "dropout": 0.1, "weight_decay": 5e-5, "size": "M"}
# the paper's d 50 is no power of two; 2^6 = 64 is the nearest (Kang & McAuley 2018, p.7)
SASREC_REFERENCE = {"lr": 1e-3, "dropout": 0.5, "log2_hidden": 6, "blocks": 2, "log2_heads": 0}
GRID_POINTS = [{"input": "l2", "normalize_residuals": True}, {"input": "l2", "normalize_residuals": False},
               {"input": "center_l2", "normalize_residuals": True},
               {"input": "center_l2", "normalize_residuals": False}]
# one point per space besides the reference and the grid, at the other ends of the ranges
OTHER_POINTS = [(("A", "rqvae"), {"lr": 3e-3, "beta": 2.0, "latent": 64}),
                (("A", "fsq"), {"levels": "2x8", "lr": 1e-4, "loss": "mse"}),
                (("A", "rfsq"), {"levels": "2x8", "dropout": 0.0, "lr": 1e-2, "loss": "mse"}),
                (("B", "rqvae"), {"lr": 3e-3, "dropout": 0.3, "weight_decay": 5e-3, "size": "M"}),
                (("S", "sasrec"), {"lr": 1e-2, "dropout": 0.0, "log2_hidden": 8, "blocks": 3, "log2_heads": 2})]
REFERENCES = {("A", "rqvae"): RQVAE_REFERENCE, ("A", "fsq"): FSQ_REFERENCE, ("A", "rfsq"): RFSQ_REFERENCE,
              ("B", "rqvae"): RECOMMENDER_REFERENCE, ("S", "sasrec"): SASREC_REFERENCE}
# every point of every study: the references, the grid points and the other points
ALL_POINTS = [(study, params) for study, params in REFERENCES.items()] \
    + [(("A", "rqkmeans"), point) for point in GRID_POINTS] + OTHER_POINTS


def overrides_of(study, params):
    return space(*study)(FixedTrial(params))


def test_rqvae_space_sets_learning_rate_beta_and_latent_dimension():
    assert overrides_of(("A", "rqvae"), {"lr": 0.005, "beta": 0.5, "latent": 64}) == Overrides(
        quantizer={"train.learning_rate": 0.005, "model.beta": 0.5, "model.latent_dimension": 64}, recommender={})


def test_fsq_space_maps_the_levels_name_to_the_level_list():
    assert overrides_of(("A", "fsq"), {"levels": "4-4-4-4", "lr": 0.002, "loss": "mse"}) == Overrides(
        quantizer={"model.level_list": [4, 4, 4, 4], "train.learning_rate": 0.002, "model.loss_type": "mse"},
        recommender={})


def test_rfsq_latent_dimension_is_the_number_of_channels_of_the_levels():
    assert overrides_of(("A", "rfsq"), {"levels": "2x8", "dropout": 1.0, "lr": 0.002, "loss": "l1"}) == Overrides(
        quantizer={"model.level_list": [2] * 8, "model.latent_dimension": 8, "model.quantizer_dropout": 1.0,
                   "train.learning_rate": 0.002, "model.loss_type": "l1"}, recommender={})


def test_rqkmeans_space_sets_input_normalization_and_residual_normalization():
    assert overrides_of(("A", "rqkmeans"), {"input": "l2", "normalize_residuals": False}) == Overrides(
        quantizer={"data.input_normalization": "l2", "model.normalize_residuals": False}, recommender={})


def test_sasrec_space_maps_the_exponents_to_widths_and_sets_no_quantizer():
    # 2^7 = 128 hidden, 2^2 = 4 heads; Optuna's third step is 0.30000000000000004, the config gets 0.3
    params = {"lr": 0.002, "dropout": 0.30000000000000004, "log2_hidden": 7, "blocks": 3, "log2_heads": 2}
    assert overrides_of(("S", "sasrec"), params) == Overrides(
        quantizer={}, recommender={"sasrec.learning_rate": 0.002, "sasrec.dropout": 0.3, "sasrec.hidden_dim": 128,
                                   "sasrec.num_blocks": 3, "sasrec.num_heads": 4})


# M doubles every width of S (TIGER's model): d_model, d_ff and the attention's heads at d_kv 64
@pytest.mark.parametrize("size, d_model, d_ff, num_heads", [("M", 256, 2048, 12), ("S", 128, 1024, 6)])
def test_recommender_space_sets_the_schedule_and_the_widths_of_the_size(size, d_model, d_ff, num_heads):
    params = {"lr": 1e-3, "dropout": 0.3, "weight_decay": 1e-4, "size": size}
    assert overrides_of(("B", "rqvae"), params) == Overrides(
        quantizer={}, recommender={"seq2seq.use_lr_scheduler": True,
                                   "seq2seq.learning_rate": 1e-3, "seq2seq.dropout": 0.3,
                                   "seq2seq.weight_decay": 1e-4, "seq2seq.d_model": d_model, "seq2seq.d_ff": d_ff,
                                   "seq2seq.num_heads": num_heads})


def test_overrides_hold_fresh_lists_so_a_caller_cannot_change_the_levels():
    overrides_of(("A", "fsq"), {"levels": "8-6-6", "lr": 1e-3, "loss": "l1"}).quantizer["model.level_list"].append(1)
    assert spaces.LEVELS["8-6-6"] == [8, 6, 6]


EXPECTED_DISTRIBUTIONS = [
    (("A", "rqvae"), {"lr": FloatDistribution(3e-3, 1e-2, log=True), "beta": FloatDistribution(0.1, 2.0, log=True),
                      "latent": CategoricalDistribution([32, 64])}),
    (("A", "fsq"), {"levels": CategoricalDistribution(["8-6-6", "4-4-4-4", "2x8"]),
                    "lr": FloatDistribution(1e-4, 1e-2, log=True),
                    "loss": CategoricalDistribution(["l1", "mse"])}),
    (("A", "rfsq"), {"levels": CategoricalDistribution(["8-6-6", "4-4-4-4", "2x8"]),
                     "dropout": CategoricalDistribution([0.0, 0.5, 1.0]),
                     "lr": FloatDistribution(1e-4, 1e-2, log=True),
                     "loss": CategoricalDistribution(["l1", "mse"])}),
    (("A", "rqkmeans"), {"input": CategoricalDistribution(["l2", "center_l2"]),
                         "normalize_residuals": CategoricalDistribution([True, False])}),
    (("B", "rqvae"), {"lr": FloatDistribution(1e-4, 3e-3, log=True),
                      "dropout": FloatDistribution(0.0, 0.3, step=0.1),
                      "weight_decay": FloatDistribution(1e-6, 5e-3, log=True),
                      "size": CategoricalDistribution(["S", "M"])}),
    # hidden 32-256 and 1-4 heads as exponents of two; every parameter ordered, none categorical
    (("S", "sasrec"), {"lr": FloatDistribution(1e-4, 1e-2, log=True), "dropout": FloatDistribution(0.0, 0.5, step=0.1),
                       "log2_hidden": IntDistribution(5, 8), "blocks": IntDistribution(1, 3),
                       "log2_heads": IntDistribution(0, 2)}),
]


@pytest.mark.parametrize("study, expected", EXPECTED_DISTRIBUTIONS)
def test_space_suggests_exactly_the_protocols_distributions(study, expected):
    trial = optuna.create_study().ask()
    space(*study)(trial)
    assert trial.distributions == expected


@pytest.mark.parametrize("quantizer", QUANTIZERS)
def test_phase_a_uses_the_quantizers_space(quantizer):
    assert space("A", quantizer) is {"rqvae": spaces._rqvae, "rqkmeans": spaces._rqkmeans, "fsq": spaces._fsq,
                                     "rfsq": spaces._rfsq}[quantizer]


@pytest.mark.parametrize("quantizer", QUANTIZERS)
def test_phase_b_uses_the_recommender_space_for_every_quantizer(quantizer):
    assert space("B", quantizer) is spaces._recommender


@pytest.mark.parametrize("function", [space, start_points, grid])
@pytest.mark.parametrize("phase, quantizer", INVALID_STUDIES)
def test_a_phase_the_model_does_not_have_is_rejected(function, phase, quantizer):
    with pytest.raises(ValueError):
        function(phase, quantizer)


@pytest.mark.parametrize("study", [("A", "rqvae"), ("A", "fsq"), ("A", "rfsq"), ("S", "sasrec")])
def test_a_phase_a_or_sasrec_study_starts_with_its_reference_alone(study):
    assert start_points(*study) == [REFERENCES[study]]


@pytest.mark.parametrize("quantizer", QUANTIZERS)
def test_a_phase_b_study_starts_with_the_reference_then_a_size_m_model(quantizer):
    assert start_points("B", quantizer) == [RECOMMENDER_REFERENCE, SIZE_M_START]


@pytest.mark.parametrize("study", TPE_STUDIES)
def test_every_start_point_is_enqueued_and_suggested_unchanged_in_its_space(study):
    for point in start_points(*study):
        study_ = optuna.create_study()
        study_.enqueue_trial(point)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # Optuna only warns about a point outside the ranges
            trial = study_.ask()
            space(*study)(trial)
        assert trial.params == point


@pytest.mark.parametrize("study", TPE_STUDIES)
def test_the_start_points_are_fresh_copies(study):
    for point in start_points(*study):
        point.clear()
    assert start_points(*study)[0] == REFERENCES[study]


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("study", TPE_STUDIES)
def test_the_reference_overrides_equal_the_search_config_defaults_except_phase_bs_schedule(dataset, study, tmp_path):
    overrides = overrides_of(study, REFERENCES[study])
    stage = 0 if study[0] == "A" else 1
    values = overrides.recommender if stage else overrides.quantizer
    merged = OmegaConf.load(write_resolved_config(config_parts(dataset, study[1])[stage], {}, tmp_path / "c.yaml"))
    config = OmegaConf.to_container(merged)
    values.pop("seq2seq.use_lr_scheduler", None)  # the one default Phase B does not keep, see the schedule tests
    assert {key: config[key.split(".")[0]][key.split(".")[1]] for key in values} == values


def _schedule(dataset, study, tmp_path):
    """The schedule keys of the resolved recommender config of the study's reference trial."""
    overrides = overrides_of(study, REFERENCES[study]).recommender
    config = OmegaConf.load(write_resolved_config(config_parts(dataset, study[1])[1], overrides, tmp_path / "c.yaml"))
    return {key: config.seq2seq[key] for key in ("use_lr_scheduler", "warmup_steps", "lr_min_ratio")}


@pytest.mark.parametrize("dataset", DATASETS)
def test_phase_b_trains_with_a_10k_warmup_and_a_cosine_to_a_tenth_of_the_peak(dataset, tmp_path):
    assert _schedule(dataset, ("B", "rqvae"), tmp_path) == {
        "use_lr_scheduler": True, "warmup_steps": 10000, "lr_min_ratio": 0.1}


@pytest.mark.parametrize("dataset", DATASETS)
def test_phase_a_trains_at_a_constant_learning_rate(dataset, tmp_path):
    # the finished Phase A studies ran at a constant rate; a new dataset's must be comparable
    assert _schedule(dataset, ("A", "rqvae"), tmp_path)["use_lr_scheduler"] is False


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_rqkmeans_default_is_one_point_of_its_grid(dataset, tmp_path):
    merged = OmegaConf.load(write_resolved_config(config_parts(dataset, "rqkmeans")[0], {}, tmp_path / "c.yaml"))
    default = {"input": merged.data.input_normalization, "normalize_residuals": merged.model.normalize_residuals}
    # (center_l2, True) is one of the grid points, so the default runs without a separate enqueue
    assert default == {"input": "center_l2", "normalize_residuals": True}


def test_the_rqkmeans_grid_lists_the_choices_of_its_space():
    assert grid("A", "rqkmeans") == {"input": ["l2", "center_l2"], "normalize_residuals": [True, False]}


def test_the_four_grid_points_give_four_distinct_overrides():
    overrides = [overrides_of(("A", "rqkmeans"), point).quantizer for point in GRID_POINTS]
    assert overrides == [{"data.input_normalization": "l2", "model.normalize_residuals": True},
                         {"data.input_normalization": "l2", "model.normalize_residuals": False},
                         {"data.input_normalization": "center_l2", "model.normalize_residuals": True},
                         {"data.input_normalization": "center_l2", "model.normalize_residuals": False}]


def test_rqkmeans_has_no_start_points():
    assert start_points("A", "rqkmeans") == []


@pytest.mark.parametrize("study", TPE_STUDIES)
def test_a_tpe_study_has_no_grid(study):
    assert grid(*study) is None


@pytest.mark.parametrize("quantizer", ["rqkmeans", "fsq", "rfsq"])
def test_phase_b_has_no_grid_for_any_quantizer(quantizer):
    assert grid("B", quantizer) is None


def test_the_grid_equals_the_choices_of_the_rqkmeans_space():
    trial = optuna.create_study().ask()
    space("A", "rqkmeans")(trial)
    assert grid("A", "rqkmeans") == {name: list(d.choices) for name, d in trial.distributions.items()}


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("study, params", ALL_POINTS)
def test_every_override_key_exists_in_the_search_configs(dataset, study, params, tmp_path):
    overrides = overrides_of(study, params)
    quantizer_parts, recommender_parts = config_parts(dataset, study[1])
    for parts, values in ((quantizer_parts, overrides.quantizer), (recommender_parts, overrides.recommender)):
        if values:
            write_resolved_config(parts, values, tmp_path / "c.yaml")


@pytest.mark.parametrize("study, params", ALL_POINTS)
def test_spaces_never_set_what_the_driver_sets(study, params):
    overrides = overrides_of(study, params)
    keys = [*overrides.quantizer, *overrides.recommender]
    # SASRec's epochs are set by the driver too (the SID budget); the metrics select the checkpoint
    driver = (*DRIVER_KEYS, "sasrec.num_epochs")
    metrics = ("seq2seq.checkpoint_metric", "sasrec.checkpoint_metric")
    # the metric itself, a key below it, or a section above it that would replace it
    assert [k for k in keys if k in driver or any(k == m or k.startswith(f"{m}.") or m.startswith(f"{k}.")
                                                  for m in metrics)] == []


def test_every_rqkmeans_input_choice_is_an_input_normalization_the_loader_accepts():
    assert set(spaces.RQKMEANS["input"]) <= set(INPUT_NORMALIZATIONS)


@pytest.mark.parametrize("choices", [spaces.FSQ["loss"], spaces.RFSQ["loss"]])
def test_every_loss_choice_is_l1_or_mse(choices):
    # modules/vae/model.py treats every value other than "l1" as MSE without an error, so a typo would go unnoticed
    assert set(choices) <= {"l1", "mse"}
