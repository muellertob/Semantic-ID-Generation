"""
Checkpoint selection shared by the seq2seq and SASRec trainers: the validation metric that picks
the checkpoint, how often validation runs, how a checkpoint is saved, and what the search driver
receives (the on_validation record and the training meta).
"""
import json
import os

import torch
from omegaconf import DictConfig

from utils.metrics import VALIDATION_K_LIST

DEFAULT_EVAL_EPOCH_INTERVAL = 5  # epochs between validations


def save_checkpoint(model, optimizer, scheduler, scaler, epoch, metric_val, path, metric_name="recall@5"):
    raw_model = getattr(model, '_orig_mod', model)
    torch.save({
        'epoch': epoch,
        'model_state_dict': raw_model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'scaler_state_dict': scaler.state_dict() if scaler else None,
        metric_name: metric_val,
    }, path)

def get_checkpoint_metric(config, section='seq2seq'):
    """
    Reads the optional <section>.checkpoint_metric block ('seq2seq' or 'sasrec'): the validation
    metric that selects the checkpoint (in the seq2seq trainer it also drives early stopping).

    metric: 'recall' or 'ndcg' (default 'recall'); k: one of VALIDATION_K_LIST (default 5).
    Returns (metric, k); raises ValueError for other values.
    """
    name = f"{section}.checkpoint_metric"
    block = config[section].get('checkpoint_metric', None) or {}
    if not isinstance(block, (dict, DictConfig)):
        raise ValueError(f"{name} must be a block with 'metric' and 'k', got {block!r}")
    metric, k = block.get('metric', 'recall'), block.get('k', 5)
    if metric not in ('recall', 'ndcg'):
        raise ValueError(f"{name}.metric must be 'recall' or 'ndcg', got {metric!r}")
    if isinstance(k, bool) or k not in VALIDATION_K_LIST:
        raise ValueError(f"{name}.k must be one of {VALIDATION_K_LIST}, got {k!r}")
    return metric, k


def validation_record(epoch, global_step, recall, ndcg, checkpoint_metric, best_value):
    """
    Record of one validation for an on_validation callback: {"epoch": completed epochs,
    "global_step": optimizer steps so far, "recall@k" / "ndcg@k": the validation metrics,
    "best_<checkpoint metric>": best value so far}; plain floats, so it survives JSON.
    """
    record = {"epoch": epoch, "global_step": global_step}
    record.update({f"recall@{k}": float(v) for k, v in recall.items()})
    record.update({f"ndcg@{k}": float(v) for k, v in ndcg.items()})
    record[f"best_{checkpoint_metric}"] = float(best_value)
    return record


def stop_requested(on_validation, record):
    """Passes the record to the callback; True ends training. A non-bool answer raises TypeError."""
    answer = on_validation(record)
    if not isinstance(answer, bool):
        raise TypeError(f"on_validation must return a bool, got {type(answer).__name__}")
    return answer


def write_train_meta(config, run_name, model_dir):
    """Writes {recommender_run_name, best_model_path} to general.meta_json, if set (read by the search driver)."""
    path = config.general.get('meta_json', None)
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump({"recommender_run_name": run_name,
                   "best_model_path": os.path.join(model_dir, f"{run_name}_best.pt")}, f)
