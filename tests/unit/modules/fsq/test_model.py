"""
Tests of the FSQ factories in modules/fsq/model.py.
"""
import pytest
import torch
import torch.nn as nn

from modules.fsq.model import FSQ_AutoEncoder, ResidualFSQ_AutoEncoder, FixedScaleResidualFSQ_AutoEncoder
from modules.fsq.quantization import FixedScaleResidualFSQ


# Fixture: no input normalization, the decoder is a linear layer with zero weights and bias, so x_hat = 0 and the error is x itself:
#   x = [[1, 0, ..., 0], [0, ..., 0]] (8 dimensions)
#   summed over the dimensions per item: 1 and 0, batch mean 0.5 (averaged over all 16 entries it would be 1/16)
# |1| = 1^2, so l1 and mse give the same value; all values are exact in binary floating point.
X = torch.zeros(2, 8)
X[0, 0] = 1.0


@pytest.mark.parametrize("loss_type", ["mse", "l1"])
@pytest.mark.parametrize("factory, kwargs", [
    (FSQ_AutoEncoder, {}),
    (ResidualFSQ_AutoEncoder, {"inner_dim": 4}),
    (FixedScaleResidualFSQ_AutoEncoder, {}),
])
def test_fsq_factories_sum_the_reconstruction_over_dimensions_as_rq_vae(factory, kwargs, loss_type):
    # the reconstruction is their only loss; on RQ-VAE's scale Adam's eps stays far below its gradients
    model = factory(input_dim=8, codebook_layers=3, hidden_dims=[4], latent_dim=3, level_list=[8, 6, 6],
                    loss_type=loss_type, normalize=False, **kwargs)
    model.decoder = nn.Linear(3, 8)
    nn.init.zeros_(model.decoder.weight)
    nn.init.zeros_(model.decoder.bias)
    assert model(X).reconstruction_loss.item() == 0.5


def test_fixed_scale_residual_fsq_passes_level_list_and_number_of_levels():
    # the default is 3 levels, so 2 shows that the value arrives
    model = FixedScaleResidualFSQ_AutoEncoder(input_dim=8, codebook_layers=2, hidden_dims=[4], latent_dim=2,
                                              level_list=[3, 2])
    assert type(model.quantizer) is FixedScaleResidualFSQ
    assert model.quantizer.level_list == [3, 2]
    assert model.quantizer.codebook_layers == 2


def test_fixed_scale_residual_fsq_rejects_a_latent_dimension_that_differs_from_the_number_of_channels():
    # without projections the mismatch would otherwise only fail as a shape error in the first batch
    with pytest.raises(ValueError) as error:
        FixedScaleResidualFSQ_AutoEncoder(input_dim=8, codebook_layers=3, hidden_dims=[4], latent_dim=32,
                                          level_list=[8, 6, 6])
    assert str(error.value) == ("latent_dim must equal len(level_list) = 3 (one latent dimension per FSQ channel), "
                                "got 32")

