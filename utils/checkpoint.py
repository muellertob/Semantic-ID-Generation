"""
Checkpoint selection shared by the seq2seq and SASRec trainers: the validation metric that picks
the checkpoint, how often validation runs, and how a checkpoint is saved.
"""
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
