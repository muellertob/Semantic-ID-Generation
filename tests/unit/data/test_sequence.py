"""
Tests for SemanticIDSequenceDataset / collate_fn: full histories, the one place where the
model input is cut to max_len, and the evaluation-only fields 'seen_tuples' and 'is_last';
sasrec_train_collate_fn / sasrec_eval_collate_fn: SASRec input from the SID data path.
"""
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from data.sequence import (SemanticIDSequenceDataset, collate_fn, collate_fn_with_augmentation,
                           get_max_history_len, identity_ids, sasrec_eval_collate_fn,
                           sasrec_train_collate_fn)

# 6 items with 2-layer SIDs: item i -> (i, 10 + i)
SEMANTIC_IDS = torch.stack([torch.arange(6), torch.arange(6) + 10], dim=1)


def _loo_data():
    return {"eval": {
        "userId": torch.tensor([3, 4]),
        "itemId": [[0, 1], [2, 3, 4]],
        "itemId_fut": torch.tensor([5, 5]),
    }}


def _gts_data():
    return {"test": {
        "userId": torch.tensor([3, 3, 4]),
        "itemId": [[0], [0, 1], [2, 3, 4, 0]],
        "itemId_fut": torch.tensor([1, 2, 5]),
        "is_last": torch.tensor([False, True, True]),
    }}


def test_history_and_seen_are_the_full_history():
    ds = SemanticIDSequenceDataset(_loo_data(), SEMANTIC_IDS, mode="eval")
    item = ds[1]
    assert torch.equal(item["history_tuples"], SEMANTIC_IDS[[2, 3, 4]])
    assert torch.equal(item["seen_tuples"], SEMANTIC_IDS[[2, 3, 4]])
    assert torch.equal(item["target_tuples"], SEMANTIC_IDS[[5]])
    assert item["user_id"].item() == 4


def test_without_is_last_every_row_counts_as_last():
    ds = SemanticIDSequenceDataset(_loo_data(), SEMANTIC_IDS, mode="eval")
    assert ds[0]["is_last"] is True
    batch = collate_fn([ds[0], ds[1]])
    assert batch["seen_tuples"].shape == (2, 3, 2)
    assert torch.equal(batch["seen_tuples"][0, 2], torch.tensor([-1, -1]))
    assert batch["is_last"].dtype == torch.bool and batch["is_last"].all()


def test_max_len_cuts_the_history_but_not_seen():
    ds = SemanticIDSequenceDataset(_gts_data(), SEMANTIC_IDS, mode="test")
    batch = collate_fn([ds[i] for i in range(3)], max_len=1)
    assert batch["history_tuples"].shape[1] == 1
    assert torch.equal(batch["history_tuples"][2, 0], SEMANTIC_IDS[0])
    assert batch["seen_tuples"].shape == (3, 4, 2)
    assert torch.equal(batch["seen_tuples"][2], SEMANTIC_IDS[[2, 3, 4, 0]])
    assert torch.equal(batch["seen_tuples"][0, 1:], torch.full((3, 2), -1))
    assert torch.equal(batch["is_last"], torch.tensor([False, True, True]))
    assert torch.equal(batch["user_ids"], torch.tensor([3, 3, 4]))


def test_train_mode_has_no_eval_fields():
    data = {"train": {"userId": torch.tensor([0]), "itemId": [[0, 1]], "itemId_fut": torch.tensor([2])}}
    item = SemanticIDSequenceDataset(data, SEMANTIC_IDS, mode="train")[0]
    assert "seen_tuples" not in item and "is_last" not in item
    assert set(collate_fn([item])) == {"history_tuples", "target_tuples", "user_ids"}


def _batch(histories, mode="train"):
    n = len(histories)
    data = {mode: {"userId": torch.arange(n), "itemId": histories, "itemId_fut": torch.full((n,), 5)}}
    ds = SemanticIDSequenceDataset(data, SEMANTIC_IDS, mode=mode)
    return [ds[i] for i in range(n)]


def test_collate_keeps_the_last_max_len_items_and_pads_short_rows():
    out = collate_fn(_batch([[0, 1, 2, 3, 4], [1, 2]]), max_len=3)["history_tuples"]
    assert out.shape == (2, 3, 2)
    assert torch.equal(out[0], SEMANTIC_IDS[[2, 3, 4]])
    assert torch.equal(out[1, :2], SEMANTIC_IDS[[1, 2]])
    assert torch.equal(out[1, 2], torch.tensor([-1, -1]))


def test_collate_without_max_len_keeps_the_full_history():
    out = collate_fn(_batch([[0, 1, 2, 3, 4], [1, 2]]))["history_tuples"]
    assert out.shape == (2, 5, 2)


def test_accepts_tensor_rows():
    ds = SemanticIDSequenceDataset(
        {"train": {"userId": torch.tensor([0]), "itemId": [torch.tensor([0, 1])],
                   "itemId_fut": torch.tensor([2])}}, SEMANTIC_IDS, mode="train")
    assert torch.equal(ds[0]["history_tuples"], SEMANTIC_IDS[[0, 1]])


# ---- sasrec_train_collate_fn ---------------------------------------------------------
# max_len 4; SASRec IDs = raw item IDs + 1 (0 = padding)

IDENTITY = torch.arange(10).unsqueeze(1)  # item i -> (i,)


def _sid_batch(histories, targets):
    """Output of collate_fn_with_augmentation on the identity table (right-padded with -1)."""
    history = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(h).unsqueeze(1) for h in histories], batch_first=True, padding_value=-1)
    return {"history_tuples": history,
            "target_tuples": torch.tensor(targets).view(-1, 1, 1),
            "user_ids": torch.arange(len(targets))}


def test_sasrec_batch_is_left_padded_with_the_target_at_the_last_position():
    # histories raw [0, 1] and [2, 3, 4] -> +1, left-padded: [0, 0, 1, 2] / [0, 3, 4, 5];
    # targets raw 5 and 6 -> 6 and 7 at the last position
    with patch("data.sequence.collate_fn_with_augmentation",
               return_value=_sid_batch([[0, 1], [2, 3, 4]], [5, 6])):
        batch = sasrec_train_collate_fn([], max_len=4)
    assert batch["item_seq"].tolist() == [[0, 0, 1, 2], [0, 3, 4, 5]]
    assert batch["pos_seq"].tolist() == [[0, 0, 0, 6], [0, 0, 0, 7]]


def test_sasrec_batch_with_a_full_history_has_no_padding():
    # history raw [0, 1, 2, 3] fills max_len -> [1, 2, 3, 4]; target raw 4 -> 5
    with patch("data.sequence.collate_fn_with_augmentation",
               return_value=_sid_batch([[0, 1, 2, 3]], [4])):
        batch = sasrec_train_collate_fn([], max_len=4)
    assert batch["item_seq"].tolist() == [[1, 2, 3, 4]]
    assert batch["pos_seq"].tolist() == [[0, 0, 0, 5]]


def _train_rows():
    # user 3: sequence raw 0..6, user 4: sequence raw 7, 8, 9
    return {"train": {
        "userId": torch.tensor([3, 4]),
        "itemId": [[0, 1, 2, 3, 4, 5], [7, 8]],
        "itemId_fut": torch.tensor([6, 9]),
    }}


def test_sasrec_batch_holds_the_sub_sequences_of_the_sid_models():
    # same seed -> same draws; only the item representation differs:
    # SID history = SID table at the SASRec item IDs (minus 1), the same for the target
    sid_table = torch.stack([torch.arange(10), torch.arange(10) + 10], dim=1)
    sid_items = [SemanticIDSequenceDataset(_train_rows(), sid_table)[i] for i in range(2)]
    sasrec_items = [SemanticIDSequenceDataset(_train_rows(), IDENTITY)[i] for i in range(2)]
    torch.manual_seed(0)
    sid = collate_fn_with_augmentation(sid_items, max_len=4)
    torch.manual_seed(0)
    sasrec = sasrec_train_collate_fn(sasrec_items, max_len=4)

    for row in range(2):
        items = sasrec["item_seq"][row]
        sid_history = sid["history_tuples"][row]
        assert torch.equal(sid_history[sid_history[:, 0] >= 0], sid_table[items[items > 0] - 1])
        assert torch.equal(sid["target_tuples"][row, 0], sid_table[sasrec["pos_seq"][row, -1] - 1])
    assert torch.equal(sasrec["user_ids"], sid["user_ids"])


def test_sasrec_batch_keeps_the_last_max_len_history_items():
    # one user with sequence raw 0..9; the draw is fixed to the whole sequence (start 0, end 10,
    # sub-sequence index 8): history raw 0..8 is cut to its last 4, 5..8 -> +1: [6, 7, 8, 9]
    data = {"train": {"userId": torch.tensor([0]), "itemId": [list(range(9))],
                      "itemId_fut": torch.tensor([9])}}
    items = [SemanticIDSequenceDataset(data, IDENTITY)[0]]
    with patch("torch.randint", return_value=torch.tensor([8])):
        batch = sasrec_train_collate_fn(items, max_len=4)
    assert batch["item_seq"].tolist() == [[6, 7, 8, 9]]
    assert batch["pos_seq"].tolist() == [[0, 0, 0, 10]]


# ---- sasrec_eval_collate_fn ------------------------------------------------------------

def _eval_rows(history, target):
    return {"eval": {"userId": torch.tensor([5]), "itemId": [history],
                     "itemId_fut": torch.tensor([target])}}


def _eval_batch(history, target):
    dataset = SemanticIDSequenceDataset(_eval_rows(history, target), identity_ids(10), mode="eval")
    return sasrec_eval_collate_fn([dataset[0]], max_len=4)


def test_sasrec_eval_batch_keeps_the_last_max_len_items():
    # history raw 0..5: the last 4 are raw 2..5 -> +1: [3, 4, 5, 6]
    batch = _eval_batch(list(range(6)), 6)
    assert batch["item_seq"].tolist() == [[3, 4, 5, 6]]


def test_sasrec_eval_batch_is_left_padded():
    # history raw [0, 1] -> +1, left-padded: [0, 0, 1, 2]
    batch = _eval_batch([0, 1], 2)
    assert batch["item_seq"].tolist() == [[0, 0, 1, 2]]


def test_sasrec_eval_batch_has_the_target_at_the_last_position_only():
    # history raw [0, 1], target raw 2 -> pos [0, 0, 0, 3]: the eval loss scores what training scores
    batch = _eval_batch([0, 1], 2)
    assert batch["pos_seq"].tolist() == [[0, 0, 0, 3]]


def test_sasrec_eval_batch_carries_the_fields_of_the_metric_accumulator():
    # target, user and the full (uncut) history as identity tuples, raw IDs; one row per user,
    # so it is the user's last
    batch = _eval_batch(list(range(6)), 6)
    assert set(batch) == {"item_seq", "pos_seq", "target_tuples", "user_ids", "seen_tuples", "is_last"}
    assert batch["target_tuples"].tolist() == [[[6]]]
    assert batch["user_ids"].tolist() == [5]
    assert batch["seen_tuples"].tolist() == [[[0], [1], [2], [3], [4], [5]]]
    assert batch["is_last"].tolist() == [True]


# ---- input window: each model's section, one default ---------------------------------------

def test_the_window_is_read_from_the_given_models_section():
    # different values in the two sections: each model reads its own
    config = OmegaConf.create({"seq2seq": {"max_history_len": 5}, "sasrec": {"max_history_len": 7}})
    assert (get_max_history_len(config), get_max_history_len(config, "sasrec")) == (5, 7)


def test_both_models_share_the_default_window_of_20():
    # neither section sets the key: the task window (the last 20 items) for both
    config = OmegaConf.create({"seq2seq": {}, "sasrec": {}})
    assert (get_max_history_len(config), get_max_history_len(config, "sasrec")) == (20, 20)
