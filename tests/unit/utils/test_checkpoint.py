"""
Tests of utils/checkpoint.py.
"""
import pytest
import torch
from omegaconf import OmegaConf

from utils.checkpoint import (get_checkpoint_metric, save_checkpoint, stop_requested, validation_record,
                              write_train_meta)


def test_save_checkpoint_stores_metric_under_its_name(tmp_path):
    """save_checkpoint stores the metric only under its own key (e.g. 'ndcg@10')."""
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters())
    path = str(tmp_path / "ckpt.pt")
    save_checkpoint(model, optimizer, None, None, 3, 0.25, path, "ndcg@10")
    ckpt = torch.load(path, weights_only=False)
    assert ckpt["ndcg@10"] == 0.25
    assert ckpt["epoch"] == 3
    assert "metric_name" not in ckpt
    assert "metric_value" not in ckpt


@pytest.mark.parametrize("block, expected", [
    (None, ("recall", 5)),
    ({"metric": "ndcg", "k": 10}, ("ndcg", 10)),
    ({"k": 10}, ("recall", 10)),
    ({"metric": "ndcg"}, ("ndcg", 5)),
])
def test_get_checkpoint_metric(block, expected):
    seq2seq = {} if block is None else {"checkpoint_metric": block}
    assert get_checkpoint_metric(OmegaConf.create({"seq2seq": seq2seq})) == expected


@pytest.mark.parametrize("block, expected", [
    (None, ("recall", 5)),
    ({"metric": "ndcg", "k": 10}, ("ndcg", 10)),
])
def test_get_checkpoint_metric_reads_the_given_section(block, expected):
    # a seq2seq block that differs from the sasrec one shows which section is read
    sasrec = {} if block is None else {"checkpoint_metric": block}
    config = OmegaConf.create({"seq2seq": {"checkpoint_metric": {"metric": "recall", "k": 10}},
                               "sasrec": sasrec})
    assert get_checkpoint_metric(config, section="sasrec") == expected


@pytest.mark.parametrize("bad, message", [
    ({"metric": "mrr", "k": 5}, "metric must be"),
    ({"metric": "NDCG", "k": 10}, "metric must be"),
    ({"metric": "ndcg", "k": 20}, "k must be"),
    ({"metric": "ndcg", "k": "10"}, "k must be"),
    ({"metric": "recall", "k": True}, "k must be"),
    ("ndcg@10", "must be a block"),
])
def test_get_checkpoint_metric_rejects_invalid(bad, message):
    with pytest.raises(ValueError, match=message):
        get_checkpoint_metric(OmegaConf.create({"seq2seq": {"checkpoint_metric": bad}}))


def test_validation_record_holds_plain_floats_and_the_best_value():
    # tensor values become floats, so the driver can write the record to JSON
    record = validation_record(5, 50, {5: torch.tensor(0.25)}, {5: torch.tensor(0.125)}, "ndcg@5", torch.tensor(0.5))
    assert record == {"epoch": 5, "global_step": 50, "recall@5": 0.25, "ndcg@5": 0.125, "best_ndcg@5": 0.5}
    assert [type(v) for v in record.values()] == [int, int, float, float, float]


def test_stop_requested_rejects_a_non_bool_answer():
    # a forgotten return (None) must not count as "continue"
    with pytest.raises(TypeError, match="on_validation must return a bool, got NoneType"):
        stop_requested(lambda record: None, {})


def test_write_train_meta_writes_nothing_without_meta_json(tmp_path):
    write_train_meta(OmegaConf.create({"general": {}}), "run", str(tmp_path))
    assert list(tmp_path.iterdir()) == []
