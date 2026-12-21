"""
Integration tests for test_sasrec.py: the test splits are evaluated with the SID models' metrics
and written in the meta layout of utils/meta_json.py.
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

import test_sasrec
from modules.sasrec.model import SASRec
from test_sasrec import evaluate_test_splits

REPO = Path(__file__).resolve().parents[2]  # repository root, where the scripts live

NUM_ITEMS = 24  # >= 20, the largest test k


def _scores(targets_and_ranks):
    """Scores [B, 4, NUM_ITEMS + 1] whose last position puts each raw target at the given rank."""
    scores = torch.zeros(len(targets_and_ranks), 4, NUM_ITEMS + 1)
    for row, (target, rank) in enumerate(targets_and_ranks):
        others = [i for i in range(NUM_ITEMS) if i != target]
        order = others[:rank - 1] + [target] + others[rank - 1:]
        for position, item in enumerate(order):
            scores[row, -1, item + 1] = NUM_ITEMS - position
    return scores


EMPTY_COLD = {"userId": torch.tensor([], dtype=torch.long), "itemId": [],
              "itemId_fut": torch.tensor([], dtype=torch.long), "is_last": torch.tensor([], dtype=torch.bool)}
ALL_HITS = {f"{name}@{k}": 1.0 for k in (5, 10, 20) for name in ("Recall", "NDCG")}


def _sequences(cold_rows):
    # test: user 0 targets raw 1 (rank 1) then raw 2 (rank 6, the last); user 1 target raw 4 (rank 1)
    return {
        "test": {"userId": torch.tensor([0, 0, 1]), "itemId": [[0], [0, 1], [3]],
                 "itemId_fut": torch.tensor([1, 2, 4]), "is_last": torch.tensor([False, True, True])},
        "test_cold": cold_rows,
    }


def test_gt_last_and_successive_metrics_in_the_meta():
    # successive (per-user mean): user 0 (1 + 0)/2 at k=5, (1 + 1/log2(7))/2 at k=10; user 1 = 1
    # GT Last: user 0's last row (rank 6) and user 1's row (rank 1)
    model = MagicMock(side_effect=[_scores([(1, 1), (2, 6), (4, 1)])])
    meta = evaluate_test_splits(model, _sequences(EMPTY_COLD), NUM_ITEMS, 4, "gts", torch.device("cpu"))

    ndcg6 = 1 / math.log2(7)
    assert meta["metrics"] == pytest.approx({
        "Recall@5": 0.75, "NDCG@5": 0.75, "Recall@10": 1.0, "NDCG@10": ((1 + ndcg6) / 2 + 1) / 2,
        "Recall@20": 1.0, "NDCG@20": ((1 + ndcg6) / 2 + 1) / 2})
    assert meta["metrics_last"] == pytest.approx({
        "Recall@5": 0.5, "NDCG@5": 0.5, "Recall@10": 1.0, "NDCG@10": (ndcg6 + 1) / 2,
        "Recall@20": 1.0, "NDCG@20": (ndcg6 + 1) / 2})


def test_counts_hold_the_users_and_rows_of_the_test_split():
    model = MagicMock(side_effect=[_scores([(1, 1), (2, 6), (4, 1)])])
    meta = evaluate_test_splits(model, _sequences(EMPTY_COLD), NUM_ITEMS, 4, "gts", torch.device("cpu"))
    assert meta["counts"] == {"num_users": 2, "num_rows": 3}


def test_cold_split_is_evaluated_like_the_test_split():
    # one cold row (user 1, target raw 5 at rank 1) -> meta['cold'] in the build_meta layout
    cold = {"userId": torch.tensor([1]), "itemId": [[3, 4]], "itemId_fut": torch.tensor([5]),
            "is_last": torch.tensor([True])}
    model = MagicMock(side_effect=[_scores([(1, 1), (2, 6), (4, 1)]), _scores([(5, 1)])])
    meta = evaluate_test_splits(model, _sequences(cold), NUM_ITEMS, 4, "gts", torch.device("cpu"))
    assert meta["cold"]["metrics"] == meta["cold"]["metrics_last"] == ALL_HITS
    assert meta["cold"]["counts"] == {"num_users": 1, "num_rows": 1}


def test_empty_cold_split_gives_counts_only():
    model = MagicMock(side_effect=[_scores([(1, 1), (2, 6), (4, 1)])])
    meta = evaluate_test_splits(model, _sequences(EMPTY_COLD), NUM_ITEMS, 4, "gts", torch.device("cpu"))
    assert meta["cold"] == {"counts": {"num_users": 0, "num_rows": 0}}


# ---- run_testing: a trained checkpoint, the config's protocol and window ---------------------
GTS = {"dataset": "amazon", "category": "toys", "split_protocol": "gts", "gts_q_test": 0.9, "gts_q_val": 0.9}


def _run_testing(tmp_path, window):
    """Tests a fresh checkpoint of window `window` under GTS; returns (meta JSON, forward Mock)."""
    sasrec = {"hidden_dim": 8, "num_blocks": 1, "num_heads": 1, "dropout": 0.0,
              "max_history_len": window, "batch_size": 8}
    model = SASRec(num_items=NUM_ITEMS, hidden_dim=8, num_blocks=1, num_heads=1, max_seq_len=window,
                   dropout=0.0)
    torch.save({"model_state_dict": model.state_dict()}, tmp_path / "model.pt")
    meta_path = tmp_path / "meta" / "test.json"
    config = {"sasrec": sasrec, "data": GTS,
              "general": {"seed": 1, "device": "cpu", "meta_json": str(meta_path)}}
    OmegaConf.save(OmegaConf.create(config), tmp_path / "sasrec.yaml")

    with patch("test_sasrec.load_sequences", return_value=(_sequences(EMPTY_COLD), 2, NUM_ITEMS)), \
         patch.object(SASRec, "forward", autospec=True, side_effect=SASRec.forward) as forward:
        test_sasrec.run_testing(str(tmp_path / "sasrec.yaml"), str(tmp_path / "model.pt"))
    return json.loads(meta_path.read_text()), forward


def test_testing_runs_under_the_global_temporal_split(tmp_path):
    # the meta has the GTS layout: the cold test split (empty here, so counts only)
    meta, _ = _run_testing(tmp_path, window=4)
    assert meta["cold"] == {"counts": {"num_users": 0, "num_rows": 0}}


def test_testing_uses_the_window_of_the_sasrec_section(tmp_path):
    # max_history_len 2 sizes the rebuilt model (else the 2-row checkpoint would not load) and
    # cuts every test history to its last 2 items
    _, forward = _run_testing(tmp_path, window=2)
    _, item_seq = forward.call_args_list[0].args
    assert item_seq.shape[1] == 2


def test_test_sasrec_does_not_load_the_seq2seq_scripts():
    # importing a SID script runs its module setup (logging, TF32, T5); SASRec shares only utils/
    code = "import sys, test_sasrec; print(sorted(m for m in ('train_seq2seq', 'test_seq2seq') if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
