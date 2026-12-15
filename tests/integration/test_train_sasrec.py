"""
Integration test for train_sasrec.py: the training loop trains on the sub-sequence sampler.
"""
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

import train_sasrec
from modules.sasrec.model import SASRec


def test_training_loop_trains_on_the_sub_sequence_sampler(tmp_path):
    # one user with history raw [0] and target raw 1: the sampler's only sub-sequence
    # -> +1, left-padded: input [0, 0, 0, 1], target 2 at the last position
    history = {
        "train": {"userId": torch.tensor([0]), "itemId": [[0]], "itemId_fut": torch.tensor([1])},
        "eval": {"userId": torch.tensor([0]), "itemId": [[0, 1]], "itemId_fut": torch.tensor([2])},
    }
    config = {
        "sasrec": {"hidden_dim": 8, "num_blocks": 1, "num_heads": 1, "dropout": 0.0, "max_seq_len": 4,
                   "learning_rate": 0.001, "batch_size": 8, "num_epochs": 1},
        "data": {"dataset": "amazon", "category": "toys"},
        "general": {"seed": 1, "use_wandb": False, "save_model": False, "device": "cpu"},
    }
    config_path = str(tmp_path / "sasrec.yaml")
    OmegaConf.save(OmegaConf.create(config), config_path)

    # (sequences, num_users, num_items)
    with patch("train_sasrec.load_sequences", return_value=(history, 1, 5)), \
         patch.object(SASRec, "compute_loss", autospec=True,
                      side_effect=SASRec.compute_loss) as compute_loss:
        train_sasrec.run_training(config_path)

    # first call = the training batch; the eval loss follows
    _, item_seq, pos_items, _ = compute_loss.call_args_list[0].args
    assert item_seq.tolist() == [[0, 0, 0, 1]]
    assert pos_items.tolist() == [[0, 0, 0, 2]]
