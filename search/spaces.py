"""
The search spaces of the protocol as code: per space one dict of values.

A tuple (low, high) is a log-uniform float, a list a categorical. Categorical values are strings where the config
value is a list or a model size (LEVELS, SIZES), because Optuna warns for list choices with persistent storage.
The first start point of a space is the search-config default as Optuna params; RQ-KMeans has none, its grid holds
the default. The SASRec baseline has one space (phase S), all of it numeric, see _sasrec.
"""
import dataclasses
from typing import Callable

import optuna

LEVELS = {"8-6-6": [8, 6, 6], "4-4-4-4": [4, 4, 4, 4], "2x8": [2] * 8}
# M doubles every width (model, feed-forward, attention as heads x d_kv 64) at the same depth 
# T5 widens attention by adding heads at d_kv 64 from Small to Large
SIZES = {"S": {"d_model": 128, "d_ff": 1024, "num_heads": 6}, "M": {"d_model": 256, "d_ff": 2048, "num_heads": 12}}

RQVAE = {"lr": (3e-3, 1e-2), "beta": (0.1, 2.0), "latent": [32, 64]}
FSQ = {"levels": list(LEVELS), "lr": (1e-4, 1e-2), "loss": ["l1", "mse"]}
RFSQ = {"levels": list(LEVELS), "dropout": [0.0, 0.5, 1.0], "lr": (1e-4, 1e-2), "loss": ["l1", "mse"]}
RQKMEANS = {"input": ["l2", "center_l2"], "normalize_residuals": [True, False]}
RECOMMENDER = {"lr": (1e-4, 3e-3), "weight_decay": (1e-6, 5e-3), "size": list(SIZES)}  # and _dropout
SASREC_NAME = "sasrec"  # the SASRec baseline, passed where a SID study names its quantizer

_START_POINTS = {
    "rqvae": [{"lr": 1e-2, "beta": 0.25, "latent": 32}],
    "fsq": [{"levels": "8-6-6", "lr": 1e-3, "loss": "l1"}],
    "rfsq": [{"levels": "8-6-6", "dropout": 0.5, "lr": 1e-3, "loss": "l1"}],
    # one point per size, so every study tries size M with plausible values
    "recommender": [{"lr": 5e-4, "dropout": 0.1, "weight_decay": 1e-6, "size": "S"},
                    {"lr": 3e-4, "dropout": 0.1, "weight_decay": 5e-5, "size": "M"}],
    # nearest to the paper's model (Kang & McAuley 2018, p.7): d 50 -> 2^6, 2 blocks, 1 head, dropout 0.5
    SASREC_NAME: [{"lr": 1e-3, "dropout": 0.5, "log2_hidden": 6, "blocks": 2, "log2_heads": 0}],
}


@dataclasses.dataclass(frozen=True)
class Overrides:
    """Dotted config keys -> values of the quantizer and of the recommender stage."""
    quantizer: dict
    recommender: dict


def _suggest(trial: optuna.Trial, values: dict) -> dict:
    # reads the dict as passed, so a changed module dict changes the space
    return {name: trial.suggest_float(name, *v, log=True) if isinstance(v, tuple)
            else trial.suggest_categorical(name, v) for name, v in values.items()}


def _dropout(trial: optuna.Trial, high: float) -> float:
    """0, 0.1, ..., high, numeric so TPE knows the order; rounded, since Optuna's third step is 0.30000000000000004."""
    return round(trial.suggest_float("dropout", 0.0, high, step=0.1), 1)


def _rqvae(trial: optuna.Trial) -> Overrides:
    p = _suggest(trial, RQVAE)
    return Overrides({"train.learning_rate": p["lr"], "model.beta": p["beta"],
                      "model.latent_dimension": p["latent"]}, {})


def _fsq(trial: optuna.Trial) -> Overrides:
    p = _suggest(trial, FSQ)
    return Overrides({"model.level_list": list(LEVELS[p["levels"]]), "train.learning_rate": p["lr"],
                      "model.loss_type": p["loss"]}, {})


def _rfsq(trial: optuna.Trial) -> Overrides:
    p = _suggest(trial, RFSQ)
    levels = list(LEVELS[p["levels"]])
    # without projections the latent dimension is the number of channels
    return Overrides({"model.level_list": levels, "model.latent_dimension": len(levels),
                      "model.quantizer_dropout": p["dropout"], "train.learning_rate": p["lr"],
                      "model.loss_type": p["loss"]}, {})


def _rqkmeans(trial: optuna.Trial) -> Overrides:
    p = _suggest(trial, RQKMEANS)
    return Overrides({"data.input_normalization": p["input"],
                      "model.normalize_residuals": p["normalize_residuals"]}, {})


def _recommender(trial: optuna.Trial) -> Overrides:
    """Phase B, its confirmations and the finals train with the cosine schedule; Phase A keeps the constant lr."""
    p = _suggest(trial, RECOMMENDER)
    return Overrides({}, {"seq2seq.use_lr_scheduler": True,
                          "seq2seq.learning_rate": p["lr"], "seq2seq.dropout": _dropout(trial, 0.3),
                          "seq2seq.weight_decay": p["weight_decay"], "seq2seq.d_model": SIZES[p["size"]]["d_model"],
                          "seq2seq.d_ff": SIZES[p["size"]]["d_ff"], "seq2seq.num_heads": SIZES[p["size"]]["num_heads"]})


def _sasrec(trial: optuna.Trial) -> Overrides:
    """
    The model sizes of Time to Split (Gusak et al. 2025, p.5: hidden 32-256, 1-3 blocks, 1-4 heads), dropout from 0,
    and lr one decade around the paper's 1e-3. Numeric, so TPE knows the order; widths as powers of two, so the heads
    always divide the hidden size.
    """
    return Overrides({}, {
        "sasrec.learning_rate": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "sasrec.dropout": _dropout(trial, 0.5),
        "sasrec.hidden_dim": 2 ** trial.suggest_int("log2_hidden", 5, 8),
        "sasrec.num_blocks": trial.suggest_int("blocks", 1, 3),
        "sasrec.num_heads": 2 ** trial.suggest_int("log2_heads", 0, 2)})


_PHASE_A = {"rqvae": _rqvae, "fsq": _fsq, "rfsq": _rfsq, "rqkmeans": _rqkmeans}


def _key(phase: str, quantizer: str) -> str:
    """The study's space name; confirm and final jobs replay a trial's overrides, so they have no space."""
    if (quantizer == SASREC_NAME) != (phase == "S"):
        raise ValueError(f"phase S is the SASRec baseline's only phase, got phase {phase!r} for {quantizer!r}")
    if quantizer == SASREC_NAME:
        return SASREC_NAME
    if quantizer not in _PHASE_A:
        raise ValueError(f"unknown quantizer {quantizer!r}")
    if phase not in ("A", "B"):
        raise ValueError(f"phase must be A or B, got {phase!r}")
    return quantizer if phase == "A" else "recommender"


def space(phase: str, quantizer: str) -> Callable[[optuna.Trial], Overrides]:
    key = _key(phase, quantizer)
    return {"recommender": _recommender, SASREC_NAME: _sasrec}.get(key) or _PHASE_A[key]


def start_points(phase: str, quantizer: str) -> list[dict]:
    """The points a new study trains first."""
    return [dict(point) for point in _START_POINTS.get(_key(phase, quantizer), [])]


def grid(phase: str, quantizer: str) -> dict[str, list] | None:
    key = _key(phase, quantizer)
    return {name: list(values) for name, values in RQKMEANS.items()} if key == "rqkmeans" else None
