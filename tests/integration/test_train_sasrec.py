"""
Integration tests for train_sasrec.py: the training loop trains on the sub-sequence sampler,
keeps the checkpoint with the best validation metric, and compute_metrics ranks all items at the
last position through MetricAccumulator.
"""
import json
import math
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

import train_sasrec
from data.sequence import SemanticIDSequenceDataset, identity_ids, sasrec_eval_collate_fn
from modules.sasrec.model import SASRec
from train_sasrec import compute_metrics
from utils.checkpoint import save_checkpoint
from utils.metrics import MetricAccumulator

REPO = Path(__file__).resolve().parents[2]  # repository root, where the scripts live


# one user with history raw [0] and target raw 1 (the sampler's only sub-sequence), one eval row
HISTORY = {
    "train": {"userId": torch.tensor([0]), "itemId": [[0]], "itemId_fut": torch.tensor([1])},
    "eval": {"userId": torch.tensor([0]), "itemId": [[0, 1]], "itemId_fut": torch.tensor([2])},
}
NUM_ITEMS = 10  # at least the largest validation k: the last epoch ranks the top 10
SASREC = {"hidden_dim": 8, "num_blocks": 1, "num_heads": 1, "dropout": 0.0, "max_history_len": 4,
          "learning_rate": 0.001, "batch_size": 8, "num_epochs": 1}


def _config_path(tmp_path, save_model=False, data=None, general=None, **sasrec):
    config = {
        "sasrec": {**SASREC, **sasrec},
        "data": data or {"dataset": "amazon", "category": "toys"},
        "general": {"seed": 1, "use_wandb": False, "save_model": save_model, "device": "cpu", **(general or {})},
    }
    path = str(tmp_path / "sasrec.yaml")
    OmegaConf.save(OmegaConf.create(config), path)
    return path


def test_training_loop_trains_on_the_sub_sequence_sampler(tmp_path):
    # the sub-sequence [0] -> 1, +1 and left-padded: input [0, 0, 0, 1], target 2 at the last position
    # (sequences, num_users, num_items)
    with patch("train_sasrec.load_sequences", return_value=(HISTORY, 1, NUM_ITEMS)), \
         patch.object(SASRec, "compute_loss", autospec=True,
                      side_effect=SASRec.compute_loss) as compute_loss:
        train_sasrec.run_training(_config_path(tmp_path))

    # first call = the training batch; the eval loss follows
    _, item_seq, pos_items, _ = compute_loss.call_args_list[0].args
    assert item_seq.tolist() == [[0, 0, 0, 1]]
    assert pos_items.tolist() == [[0, 0, 0, 2]]


def test_training_items_come_from_the_train_rows_not_the_eval_rows(tmp_path):
    # S^u of user 0 from the train row (history raw [0], target raw 1) is {1, 2} 1-based; the
    # eval row's target raw 2 (3 after +1) lies after the validation cut and stays drawable
    with patch("train_sasrec.load_sequences", return_value=(HISTORY, 1, NUM_ITEMS)), \
         patch("train_sasrec.sample_negatives", side_effect=train_sasrec.sample_negatives) as sample:
        train_sasrec.run_training(_config_path(tmp_path))

    # first call = the training batch
    _, _, user_items, _ = sample.call_args_list[0].args
    assert user_items == [{1, 2}]


def test_adam_uses_the_config_lr_and_the_official_betas(tmp_path):
    # official SASRec code: Adam with beta2 0.98; lr from the config
    with patch("train_sasrec.load_sequences", return_value=(HISTORY, 1, NUM_ITEMS)), \
         patch("train_sasrec.torch.optim.Adam", wraps=torch.optim.Adam) as adam:
        train_sasrec.run_training(_config_path(tmp_path))

    adam.assert_called_once()
    assert adam.call_args.kwargs == {"lr": 0.001, "betas": (0.9, 0.98)}


def _drawn_negatives(tmp_path, sequences, num_users, **sasrec):
    """Runs training; returns the negatives of every sample_negatives call, in call order."""
    drawn, sample_negatives = [], train_sasrec.sample_negatives

    def record(*args):
        negatives = sample_negatives(*args)
        drawn.append(negatives.tolist())
        return negatives

    with patch("train_sasrec.load_sequences", return_value=(sequences, num_users, NUM_ITEMS)), \
         patch("train_sasrec.sample_negatives", side_effect=record):
        train_sasrec.run_training(_config_path(tmp_path, **sasrec))
    return drawn


def test_every_epoch_uses_the_same_validation_negatives(tmp_path):
    # 1 train row, 1 eval row; calls per epoch: training batch, then validation loss
    drawn = _drawn_negatives(tmp_path, HISTORY, 1, num_epochs=2)
    assert drawn[3] == drawn[1]


def test_the_validation_loss_does_not_shift_the_training_negatives(tmp_path):
    # a second eval row (user 1, no training row, so empty S^u) makes the validation loss draw
    # once more; the training negatives of both epochs stay the same
    more_eval = {**HISTORY, "eval": {"userId": torch.tensor([0, 1]), "itemId": [[0, 1], [3]],
                                     "itemId_fut": torch.tensor([2, 4])}}
    one_eval_row = _drawn_negatives(tmp_path, HISTORY, 1, num_epochs=2)
    two_eval_rows = _drawn_negatives(tmp_path, more_eval, 2, num_epochs=2)
    # training calls: index 0 (epoch 1) and 2 (epoch 2)
    assert (two_eval_rows[0], two_eval_rows[2]) == (one_eval_row[0], one_eval_row[2])


GTS = {"dataset": "amazon", "category": "toys", "split_protocol": "gts", "gts_q_test": 0.9, "gts_q_val": 0.9}


def test_training_runs_under_the_global_temporal_split(tmp_path, monkeypatch):
    # the same rows as the SID models; the one epoch is validated and its checkpoint saved
    _, saved = _train(tmp_path, monkeypatch, [_report(0.1)], data=GTS, checkpoint_metric=NDCG10)
    assert saved == [(0, 0.1, "ndcg@10")]


def test_training_runs_on_a_dataset_without_a_category(tmp_path, monkeypatch):
    # Onion's data section has no category (as config/search/data/music4all_onion.yaml)
    onion = {"dataset": "music4all_onion", "split_protocol": "gts", "gts_q_test": 0.9, "gts_q_val": 0.9}
    _, saved = _train(tmp_path, monkeypatch, [_report(0.1)], data=onion, checkpoint_metric=NDCG10)
    assert saved == [(0, 0.1, "ndcg@10")]


def test_training_uses_the_window_of_the_sasrec_section(tmp_path):
    # max_history_len 2 cuts every history to its last 2 items and sizes the position table
    with patch("train_sasrec.load_sequences", return_value=(HISTORY, 1, NUM_ITEMS)), \
         patch.object(SASRec, "compute_loss", autospec=True,
                      side_effect=SASRec.compute_loss) as compute_loss:
        train_sasrec.run_training(_config_path(tmp_path, max_history_len=2))

    model, item_seq, _, _ = compute_loss.call_args_list[0].args
    assert (item_seq.shape[1], model.position_embedding.num_embeddings) == (2, 2)


@pytest.mark.parametrize("num_workers, persistent", [(2, True), (0, False)])
def test_loaders_keep_their_workers_between_epochs(tmp_path, num_workers, persistent):
    # with workers, both loaders keep them for the whole run (PyTorch allows it only with workers);
    # the loaders are built with 0 workers here, so the test starts no processes
    def built_without_processes(*args, **kwargs):
        return DataLoader(*args, **{**kwargs, "num_workers": 0, "persistent_workers": False})

    with patch("train_sasrec.load_sequences", return_value=(HISTORY, 1, NUM_ITEMS)), \
         patch("train_sasrec.DataLoader", side_effect=built_without_processes) as loader:
        train_sasrec.run_training(_config_path(tmp_path, num_workers=num_workers))
    assert [call.kwargs["persistent_workers"] for call in loader.call_args_list] == [persistent, persistent]


@pytest.mark.parametrize("dataset", ["toys", "music4all_onion"])
def test_the_sasrec_configs_use_the_rows_of_the_sid_search(dataset):
    # same dataset, protocol and quantiles, so the same train / eval / test rows
    sasrec = OmegaConf.load(REPO / "config" / "sasrec" / f"{dataset}.yaml")
    sid = OmegaConf.load(REPO / "config" / "search" / "data" / f"{dataset}.yaml")
    assert sasrec.data == sid.data


# ---- checkpoint selection ----------------------------------------------------------------
# compute_metrics is replaced by fixed reports, one per evaluation, and save_checkpoint by a Mock;
# each saved checkpoint is read back as (epoch index, value, metric name).
NDCG10 = {"metric": "ndcg", "k": 10}


def _report(ndcg10, recall5=0.1):
    return {"recall": {5: recall5, 10: 0.5}, "ndcg": {5: 0.1, 10: ndcg10}}


def _train(tmp_path, monkeypatch, reports, resume_path=None, data=None, **sasrec):
    """Runs training; returns the compute_metrics Mock and the saved (epoch, value, name) list."""
    monkeypatch.chdir(tmp_path)  # the checkpoint folder is relative to the working directory
    config_path = _config_path(tmp_path, save_model=True, data=data, **sasrec)
    with patch("train_sasrec.load_sequences", return_value=(HISTORY, 1, NUM_ITEMS)), \
         patch("train_sasrec.compute_metrics", side_effect=reports) as compute, \
         patch("train_sasrec.save_checkpoint") as save:
        train_sasrec.run_training(config_path, resume_path=resume_path)
    saved = [(c.args[4], c.args[5], c.args[7]) for c in save.call_args_list]
    return compute, saved


def test_invalid_checkpoint_metric_fails_before_data_is_loaded(tmp_path):
    config_path = _config_path(tmp_path, checkpoint_metric={"metric": "ndcg", "k": 20})
    with patch("train_sasrec.load_sequences") as load, \
         pytest.raises(ValueError, match="sasrec.checkpoint_metric.k"):
        train_sasrec.run_training(config_path)
    load.assert_not_called()


def test_the_configured_metric_picks_the_checkpoint(tmp_path, monkeypatch):
    # Recall@5 rises at every evaluation, NDCG@10 peaks at the second (epoch index 1)
    reports = [_report(0.2, recall5=0.1), _report(0.4, recall5=0.2), _report(0.3, recall5=0.3)]
    _, saved = _train(tmp_path, monkeypatch, reports,
                      num_epochs=3, eval_epoch_interval=1, checkpoint_metric=NDCG10)
    assert saved == [(0, 0.2, "ndcg@10"), (1, 0.4, "ndcg@10")]


def test_a_tie_keeps_the_earlier_checkpoint(tmp_path, monkeypatch):
    # NDCG@10 0.2 -> 0.3 -> 0.3: the third evaluation is no improvement
    reports = [_report(0.2), _report(0.3), _report(0.3)]
    _, saved = _train(tmp_path, monkeypatch, reports,
                      num_epochs=3, eval_epoch_interval=1, checkpoint_metric=NDCG10)
    assert saved == [(0, 0.2, "ndcg@10"), (1, 0.3, "ndcg@10")]


def test_training_runs_all_epochs_without_early_stopping(tmp_path, monkeypatch):
    # two evaluations without improvement (patience would stop here); the 4th epoch is still
    # reached and its better model saved
    reports = [_report(0.4), _report(0.1), _report(0.1), _report(0.5)]
    _, saved = _train(tmp_path, monkeypatch, reports,
                      num_epochs=4, eval_epoch_interval=1, checkpoint_metric=NDCG10)
    assert saved == [(0, 0.4, "ndcg@10"), (3, 0.5, "ndcg@10")]


def test_evaluation_runs_every_interval_and_on_the_last_epoch(tmp_path, monkeypatch):
    # 7 epochs, interval 5: evaluations after epochs 5 and 7 (indices 4, 6); rising values save both
    reports = [_report(0.1), _report(0.2)]
    _, saved = _train(tmp_path, monkeypatch, reports,
                      num_epochs=7, eval_epoch_interval=5, checkpoint_metric=NDCG10)
    assert saved == [(4, 0.1, "ndcg@10"), (6, 0.2, "ndcg@10")]


def test_resume_restores_the_best_value_from_its_key(tmp_path, monkeypatch):
    # stored best NDCG@10 0.5 at epoch index 0; the one resumed epoch reaches 0.4, no improvement
    model = SASRec(num_items=NUM_ITEMS, hidden_dim=8, num_blocks=1, num_heads=1, max_seq_len=4, dropout=0.0)
    optimizer = torch.optim.Adam(model.parameters())
    resume_path = str(tmp_path / "resume.pt")
    save_checkpoint(model, optimizer, None, None, 0, 0.5, resume_path, "ndcg@10")

    compute, saved = _train(tmp_path, monkeypatch, [_report(0.4)], resume_path=resume_path,
                            num_epochs=2, eval_epoch_interval=1, checkpoint_metric=NDCG10)
    assert compute.call_count == 1
    assert saved == []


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


# ---- search driver interface: on_validation, checkpoint folder and name, training meta ---------
# 10 epochs, validation every 5; the fixture has one training row, so one optimizer step per epoch;
# recall@5 0.1, recall@10 0.5 and ndcg@5 0.1 in every report (_report's defaults):
#
# validation | epoch | global_step | ndcg@10 | best_ndcg@10 | checkpoint saved
#     1      |   5   |      5      |   0.1   |     0.1      | yes (new best)
#     2      |  10   |     10      |   0.2   |     0.2      | yes (new best)
def _record(epoch, step, ndcg10, best):
    return {"epoch": epoch, "global_step": step, "recall@5": 0.1, "recall@10": 0.5,
            "ndcg@5": 0.1, "ndcg@10": ndcg10, "best_ndcg@10": best}


def _train_with_callback(tmp_path, monkeypatch, answers, general=None, sequences=HISTORY, batch_size=8):
    """Runs 10 epochs; returns (records, compute_metrics Mock, save_checkpoint paths)."""
    monkeypatch.chdir(tmp_path)  # the default checkpoint folder is relative to the working directory
    records, answers = [], iter(answers)

    def on_validation(record):
        records.append(record)
        return next(answers)

    config_path = _config_path(tmp_path, save_model=True, general=general, num_epochs=10,
                               eval_epoch_interval=5, checkpoint_metric=NDCG10, batch_size=batch_size)
    with patch("train_sasrec.load_sequences", return_value=(sequences, 2, NUM_ITEMS)), \
         patch("train_sasrec.compute_metrics", side_effect=[_report(0.1), _report(0.2)]) as compute, \
         patch("train_sasrec.save_checkpoint") as save:
        train_sasrec.run_training(config_path, on_validation=on_validation)
    return records, compute, [c.args[6] for c in save.call_args_list]


def test_the_callback_gets_one_record_per_validation(tmp_path, monkeypatch):
    # the seq2seq trainer's record, so the search driver reports SASRec to Optuna unchanged
    records, _, _ = _train_with_callback(tmp_path, monkeypatch, [False, False])
    assert records == [_record(5, 5, 0.1, 0.1), _record(10, 10, 0.2, 0.2)]


def test_global_step_counts_optimizer_steps(tmp_path, monkeypatch):
    # two users at batch size 1: two optimizer steps per epoch, so steps 10 and 20 at epochs 5 and 10
    two_users = {"train": {"userId": torch.tensor([0, 1]), "itemId": [[0], [2]], "itemId_fut": torch.tensor([1, 3])},
                 "eval": HISTORY["eval"]}
    records, _, _ = _train_with_callback(tmp_path, monkeypatch, [False, False], sequences=two_users, batch_size=1)
    assert [(r["epoch"], r["global_step"]) for r in records] == [(5, 10), (10, 20)]


def test_true_stops_training_after_that_validation(tmp_path, monkeypatch):
    # stop at the first validation: its new best is saved, no second validation runs
    records, compute, saved = _train_with_callback(tmp_path, monkeypatch, [True])
    assert (records, compute.call_count, saved) == ([_record(5, 5, 0.1, 0.1)], 1, ["models/sasrec/sasrec-toys_best.pt"])


def test_the_callback_must_return_a_bool(tmp_path, monkeypatch):
    # a forgotten return (None) must not count as "continue"
    with pytest.raises(TypeError, match="on_validation must return a bool, got NoneType"):
        _train_with_callback(tmp_path, monkeypatch, [None])


def test_checkpoint_folder_and_name_come_from_the_driver_keys(tmp_path, monkeypatch):
    general = {"recommender_model_dir": str(tmp_path / "checkpoints"), "run_name": "recommender"}
    _, _, saved = _train_with_callback(tmp_path, monkeypatch, [False, False], general=general)
    assert saved == [str(tmp_path / "checkpoints" / "recommender_best.pt")] * 2


def test_without_the_driver_keys_the_checkpoint_goes_to_models_sasrec(tmp_path, monkeypatch):
    # no W&B run, so the name is the fallback sasrec-<category>
    _, _, saved = _train_with_callback(tmp_path, monkeypatch, [False, False])
    assert saved == ["models/sasrec/sasrec-toys_best.pt"] * 2


def test_the_training_meta_names_the_saved_checkpoint(tmp_path, monkeypatch):
    # the search driver reads best_model_path to test a final run
    general = {"recommender_model_dir": str(tmp_path / "checkpoints"), "run_name": "recommender",
               "meta_json": str(tmp_path / "meta" / "recommender.json")}
    _train_with_callback(tmp_path, monkeypatch, [False, False], general=general)
    meta = json.loads((tmp_path / "meta" / "recommender.json").read_text())
    assert meta == {"recommender_run_name": "recommender",
                    "best_model_path": str(tmp_path / "checkpoints" / "recommender_best.pt")}


def test_without_meta_json_no_meta_is_written(tmp_path, monkeypatch):
    # only the config file is in the folder (the checkpoint save is mocked)
    _train_with_callback(tmp_path, monkeypatch, [False, False])
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == ["sasrec.yaml"]


def test_train_sasrec_does_not_load_the_seq2seq_scripts():
    # importing a SID script runs its module setup (logging, TF32, T5); SASRec shares only utils/
    code = "import sys, train_sasrec; print(sorted(m for m in ('train_seq2seq', 'test_seq2seq') if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
