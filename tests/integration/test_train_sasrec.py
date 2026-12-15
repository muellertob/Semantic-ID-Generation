"""
Integration tests for train_sasrec.py: the training loop trains on the sub-sequence sampler, and
compute_metrics ranks all items at the last position through MetricAccumulator.
"""
import math
from unittest.mock import MagicMock, patch

import pytest
import torch
from omegaconf import OmegaConf

import train_sasrec
from data.sequence import SemanticIDSequenceDataset, identity_ids, sasrec_eval_collate_fn
from modules.sasrec.model import SASRec
from train_sasrec import compute_metrics
from utils.metrics import MetricAccumulator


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


# ---- compute_metrics -------------------------------------------------------------------
# 6 items, max_len 4, one eval row with target raw 2 (score index 3 = raw + 1). The model is a
# Mock returning fixed scores [1, max_len, 7]; index 0 is padding.

def _loader(history=(0, 1)):
    rows = {"eval": {"userId": torch.tensor([0]), "itemId": [list(history)], "itemId_fut": torch.tensor([2])}}
    dataset = SemanticIDSequenceDataset(rows, identity_ids(6), mode="eval")
    return [sasrec_eval_collate_fn([dataset[0]], max_len=4)]


def _scores(last, second_last=None):
    """Scores [1, 4, 7]: `last` at the last position, `second_last` at position -2."""
    scores = torch.zeros(1, 4, 7)
    scores[0, -1] = torch.tensor(last)
    if second_last is not None:
        scores[0, -2] = torch.tensor(second_last)
    return scores


def _metrics(scores, history=(0, 1)):
    model = MagicMock(return_value=scores)
    return compute_metrics(model, _loader(history), torch.device("cpu"), k_list=[1, 5])


def test_only_the_last_position_is_ranked():
    # position -2: the target (index 3) is best; position -1: the target is third
    report = _metrics(_scores(last=[0, .1, .2, .7, .3, .9, .8], second_last=[0, 0, 0, 1, 0, 0, 0]))
    assert report["recall"] == {1: 0.0, 5: 1.0}


def test_padding_is_not_a_candidate():
    # padding scores highest, the target second -> the target is rank 1
    report = _metrics(_scores(last=[9, .1, .2, .8, .3, .4, .5]))
    assert report["recall"] == {1: 1.0, 5: 1.0}


def test_seen_items_are_not_filtered():
    # the target (raw 2) is also the only history item and scores highest: a hit at rank 1,
    # and 1 of the top 5 slots holds a seen item
    report = _metrics(_scores(last=[0, .1, .2, .9, .3, .4, .5]), history=(2,))
    assert report["recall"] == {1: 1.0, 5: 1.0}
    assert report["seen_at_k"] == {1: 1.0, 5: 0.2}


def test_metric_values_of_a_target_at_rank_two():
    # rank 2: Recall@1 0, Recall@5 1, NDCG@5 = 1/log2(3)
    report = _metrics(_scores(last=[0, .1, .2, .8, .3, .4, .9]))
    assert report["recall"] == {1: 0.0, 5: 1.0}
    assert report["ndcg"] == pytest.approx({1: 0.0, 5: 1 / math.log2(3)})  # float32 discounts


def test_candidates_are_all_items_as_raw_ids():
    # padding scores highest; the top 5 are indices 6, 5, 4, 3, 2 -> raw IDs 5, 4, 3, 2, 1
    with patch.object(MetricAccumulator, "update", autospec=True,
                      side_effect=MetricAccumulator.update) as update:
        _metrics(_scores(last=[9, .1, .2, .3, .4, .5, .6]))
    predictions = update.call_args.args[1]
    assert predictions.tolist() == [[[5], [4], [3], [2], [1]]]
