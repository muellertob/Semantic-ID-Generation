"""
Integration tests for the quantizer training script (train_quantizer.py): model construction from the config and
the batches and the logged epoch statistics of the training loop.
"""
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from modules.fsq.quantization import FixedScaleResidualFSQ
from schemas.vae import VaeOutput
from train_quantizer import create_model, train
from utils.seed import get_seeded_generator


def _rqvae_config(**model):
    return OmegaConf.create({"model": {
        "quantizer_type": "rqvae", "latent_dimension": 2, "hidden_dimensions": [4], "codebook_layers": 2,
        "codebook_size": 2, "beta": 0.25, "quantization_method": "ste", "distance_method": "l2",
        "normalize_inputs": False, "commit_all_levels": False, **model}})


def test_create_model_passes_commit_all_levels_to_the_quantizer():
    # the default is False, so True shows that the config value arrives
    model = create_model(_rqvae_config(commit_all_levels=True), input_dim=8)
    assert model.quantizer.commit_all_levels is True


def test_create_model_passes_beta_to_every_level():
    # the default is 0.25, so 3.0 shows that the config value arrives
    model = create_model(_rqvae_config(beta=3.0), input_dim=8)
    assert [layer.quantize_loss.beta for layer in model.quantizer.quantization_layers] == [3.0, 3.0]


def test_create_model_rejects_the_former_commitment_weight():
    # a stored config with the old key would otherwise train with a weight input_dim / latent_dim times too small
    # (24 in the real configs); the message gives the equivalent beta: 0.25 * input_dim 8 / latent_dim 2 = 1.0
    with pytest.raises(ValueError) as error:
        create_model(_rqvae_config(commitment_weight=0.25), input_dim=8)
    assert str(error.value) == (
        "model.commitment_weight (loss averaged over dimensions) was replaced by model.beta (TIGER's loss, "
        "summed over dimensions); the same weighting of the encoder terms is "
        "model.beta = commitment_weight * input_dim / latent_dim = 1.0")


def _rfsq_fixed_config(**model):
    return OmegaConf.create({"model": {
        "quantizer_type": "rfsq_fixed", "latent_dimension": 2, "hidden_dimensions": [4], "codebook_layers": 2,
        "level_list": [3, 2], "loss_type": "l1", "normalize_inputs": False, **model}})


def test_create_model_builds_the_fixed_scale_quantizer_with_level_list_and_number_of_levels():
    # the default is 3 levels, so 2 shows that the config value arrives
    model = create_model(_rfsq_fixed_config(), input_dim=8)
    assert type(model.quantizer) is FixedScaleResidualFSQ
    assert list(model.quantizer.level_list) == [3, 2]
    assert model.quantizer.codebook_layers == 2


def test_create_model_passes_the_loss_type_for_the_fixed_scale_quantizer():
    # the default is "mse"; a silent "mse" would change the numbers
    model = create_model(_rfsq_fixed_config(), input_dim=8)
    assert model.loss_type == "l1"


def test_the_shipped_fixed_scale_config_builds_with_288_values_per_level():
    # the model is only built if latent_dimension and level_list in the file fit together; 8 * 6 * 6 = 288
    model = create_model(OmegaConf.load("config/fsq/amazon_toy_rfsq_fixed_gts.yaml"), input_dim=768)
    assert model.quantizer.codebook_size == 288


def test_create_model_passes_the_quantizer_dropout_to_the_fixed_scale_quantizer():
    # the default is 0, so 0.5 shows that the config value arrives
    model = create_model(_rfsq_fixed_config(quantizer_dropout=0.5), input_dim=8)
    assert model.quantizer.quantizer_dropout == 0.5


def test_create_model_rejects_quantizer_dropout_for_another_quantizer_type():
    # the run would otherwise train without dropout under a config that claims it
    config = OmegaConf.create({"model": {
        "quantizer_type": "rfsq", "latent_dimension": 2, "hidden_dimensions": [4], "codebook_layers": 2,
        "level_list": [3, 2], "inner_dim": 4, "normalize_inputs": False, "quantizer_dropout": 0.5}})
    with pytest.raises(ValueError) as error:
        create_model(config, input_dim=8)

    assert str(error.value) == "model.quantizer_dropout is only implemented for quantizer_type 'rfsq_fixed', got 'rfsq'"


def _train_one_epoch(n_items, batch_size):
    """Trains one epoch on n_items random items with the input BatchNorm on; returns the mock that wraps the forward pass."""
    model = create_model(_rfsq_fixed_config(normalize_inputs=True), input_dim=8)
    config = OmegaConf.create({"data": {"batch_size": batch_size}, "general": {"seed": 42, "use_wandb": False},
                               "model": {"quantizer_type": "rfsq_fixed"}, "train": {}})
    with patch.object(model, "forward", wraps=model.forward) as forward:
        train(model, torch.randn(n_items, 8), torch.optim.Adam(model.parameters()), 1, torch.device("cpu"), config)
    return forward


# items = full batches + left over; the left-over items are not trained on
#   5 = 2 + 2 + 1: the Onion case (one item left, the input BatchNorm raises)
#   5 = 3 + 2:     two items left, whose BatchNorm statistics degenerate
#   4 = 2 + 2:     nothing left
@pytest.mark.parametrize("n_items, batch_size, batch_sizes", [(5, 2, [2, 2]), (5, 3, [3]), (4, 2, [2, 2])])
def test_train_uses_full_batches_only(n_items, batch_size, batch_sizes):
    forward = _train_one_epoch(n_items, batch_size)
    assert [call.args[0].shape[0] for call in forward.call_args_list] == batch_sizes


def test_train_rejects_a_batch_size_larger_than_the_data():
    # with full batches only, the epoch would have no step and the Semantic IDs would come from an untrained model
    with pytest.raises(ValueError) as error:
        _train_one_epoch(n_items=2, batch_size=3)
    assert str(error.value) == ("data.batch_size is 3 but there are only 2 items to train on: "
                                "with full batches only, an epoch would have no training step")


def _forward_batches(data, batch_size, epochs, device):
    """Trains on `data` with the forward pass wrapped; returns the batches the forward pass received, in order."""
    model = create_model(_rfsq_fixed_config(), input_dim=8).to(device)
    config = OmegaConf.create({"data": {"batch_size": batch_size}, "general": {"seed": 42, "use_wandb": False},
                               "model": {"quantizer_type": "rfsq_fixed"}, "train": {}})
    with patch.object(model, "forward", wraps=model.forward) as forward:
        train(model, data, torch.optim.Adam(model.parameters()), epochs, device, config)
    return [call.args[0] for call in forward.call_args_list]


# 5 items at batch 2 for 2 epochs: 2 full batches per epoch, one item left out each time. The second epoch's order
# comes from the same generator after the first, so it matches only if the loader draws from it as shuffle=True does.
# Rows the reference loader yields with seed 42 (torch 2.12):
#   epoch   batches            left out
#   1       [1, 3], [2, 4]     0
#   2       [0, 3], [2, 1]     4
def test_train_batches_are_those_of_the_shuffling_dataloader():
    data = torch.arange(40, dtype=torch.float32).reshape(5, 8)  # every row distinct
    reference = DataLoader(data, batch_size=2, shuffle=True, drop_last=True, generator=get_seeded_generator(42))
    expected = [batch.tolist() for _ in range(2) for batch in reference]
    batches = _forward_batches(data, batch_size=2, epochs=2, device=torch.device("cpu"))
    assert [batch.tolist() for batch in batches] == expected


def test_train_batches_are_float32_also_from_float64_data():
    batches = _forward_batches(torch.randn(4, 8, dtype=torch.float64), batch_size=2, epochs=1,
                               device=torch.device("cpu"))
    assert [batch.dtype for batch in batches] == [torch.float32, torch.float32]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_train_batches_are_on_the_training_device():
    batches = _forward_batches(torch.randn(4, 8), batch_size=2, epochs=1, device=torch.device("cuda"))
    assert [batch.device.type for batch in batches] == ["cuda", "cuda"]


def _train_with_outputs(n_items, outputs):
    """Trains one epoch at batch size 2 with the forward pass returning `outputs` in turn; returns the epoch stats."""
    model = create_model(_rfsq_fixed_config(), input_dim=8)
    config = OmegaConf.create({"data": {"batch_size": 2}, "general": {"seed": 42, "use_wandb": False},
                               "model": {"quantizer_type": "rfsq_fixed"}, "train": {}})
    with patch.object(model, "forward", side_effect=outputs):
        return train(model, torch.randn(n_items, 8), torch.optim.SGD(model.parameters(), lr=0.1), 1,
                     torch.device("cpu"), config)


def _output(loss, reconstruction_loss, quantization_loss, p_unique_ids, layer_coverages):
    # a leaf that needs a gradient, so that the loop's backward pass runs
    return VaeOutput(loss=torch.tensor(loss, requires_grad=True),
                     reconstruction_loss=torch.tensor(reconstruction_loss),
                     quantization_loss=torch.tensor(quantization_loss),
                     metrics={"p_unique_ids": torch.tensor(p_unique_ids),
                              "layer_coverages": torch.tensor(layer_coverages)})


# value                 step 1      step 2      epoch stat
# Loss                  1.0         3.0         2.0    mean over the steps
# Reconstruction Loss   0.25        0.75        0.5
# Quantization Loss     0.75        2.25        1.5
# p_unique_ids          0.5         1.0         0.75
# layer_coverages       [1, 2]      [3, 4]      2.5    per-level means [2, 3], then their mean
def test_train_logs_the_mean_over_the_steps_of_every_loss_and_metric():
    results = _train_with_outputs(4, [_output(1.0, 0.25, 0.75, 0.5, [1.0, 2.0]),
                                      _output(3.0, 0.75, 2.25, 1.0, [3.0, 4.0])])
    assert results == [{"Epoch": 0, "Learning Rate": 0.1, "Loss": 2.0, "Reconstruction Loss": 0.5,
                        "Quantization Loss": 1.5, "p_unique_ids": 0.75, "layer_coverages": 2.5}]


def _host_reads_in_one_epoch(n_items, monkeypatch):
    """Counts the calls that copy a tensor to the host (each one waits for the GPU) in one epoch at batch size 2."""
    reads = []
    for name in ("item", "cpu", "tolist"):
        original = getattr(torch.Tensor, name)
        monkeypatch.setattr(torch.Tensor, name,
                            lambda self, *args, _name=name, _original=original, **kwargs:
                            reads.append(_name) or _original(self, *args, **kwargs))
    _train_with_outputs(n_items, [_output(1.0, 0.25, 0.75, 0.5, [1.0, 2.0])] * (n_items // 2))
    monkeypatch.undo()
    return reads


def test_train_host_reads_do_not_grow_with_the_number_of_steps(monkeypatch):
    # 2 steps vs 4 steps: a read in every step would give the larger epoch more reads
    assert _host_reads_in_one_epoch(8, monkeypatch) == _host_reads_in_one_epoch(4, monkeypatch)


@pytest.mark.parametrize("path", ["config/fsq/amazon_toy_gts.yaml", "config/fsq/amazon_toy_rfsq_fixed_gts.yaml",
                                  "config/fsq/onion_gts.yaml", "config/fsq/onion_rfsq_fixed_gts.yaml"])
def test_shipped_fsq_configs_train_with_the_batch_size_of_rq_vae(path):
    # FSQ and residual FSQ use the 1024 of RQ-VAE on both datasets (the earlier 256 is no longer the setting)
    assert OmegaConf.load(path).data.batch_size == 1024
