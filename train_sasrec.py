import logging
import os
from functools import partial

import torch
import torch.nn.functional as F
import wandb
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.factory import load_sequences
from data.sequence import (SemanticIDSequenceDataset, get_max_history_len, identity_ids,
                           sasrec_eval_collate_fn, sasrec_train_collate_fn)
from modules.sasrec.model import SASRec, sample_negatives
from utils.checkpoint import (DEFAULT_EVAL_EPOCH_INTERVAL, get_checkpoint_metric, save_checkpoint, stop_requested,
                              validation_record, write_train_meta)
from utils.metrics import MetricAccumulator, VALIDATION_K_LIST
from utils.wandb import get_run_name, wandb_init, wandb_login
from utils.seed import set_seed, seed_worker, get_seeded_generator

logger = logging.getLogger(__name__)


def training_items_per_user(train_rows):
    """
    S^u of the negative sampler: per user, the 1-based items of their training rows (history and
    target), i.e. their interactions up to the validation cut.
    """
    items = {}
    for user, history, target in zip(train_rows['userId'].tolist(), train_rows['itemId'],
                                     train_rows['itemId_fut'].tolist()):
        items.setdefault(user, set()).update(item + 1 for item in [*history, target])
    return items


def compute_metrics(model, dataloader, device, k_list):
    """
    Retrieval metrics of SASRec through MetricAccumulator, as for the SID models: the scores at
    the last position rank all items (padding excluded, seen items not filtered), and the top
    max(k_list) item IDs enter as one-element tuples of the identity table.

    Returns the MetricAccumulator report (see utils/metrics.py).
    """
    model.eval()
    accumulator = MetricAccumulator(k_list=k_list, num_layers=1)
    with torch.no_grad():
        for batch in dataloader:
            scores = model(batch['item_seq'].to(device))[:, -1]  # [B, num_items + 1]
            scores[:, 0] = float('-inf')  # padding is not an item
            top_items = scores.topk(max(k_list), dim=-1).indices - 1  # raw item IDs
            accumulator.update(top_items.unsqueeze(-1), batch['target_tuples'].to(device),
                               user_ids=batch['user_ids'].to(device),
                               seen_tuples=batch['seen_tuples'].to(device),
                               is_last=batch['is_last'].to(device))
    return accumulator.compute()


def run_training(config_path, resume_path=None, overrides=None, on_validation=None):
    """
    Main SASRec training loop.

    Args:
        config_path: path to YAML config file
        resume_path: optional path to checkpoint for resuming
        on_validation: optional callable with the seq2seq trainer's contract (utils/checkpoint.py
            validation_record): called once per validation after the checkpoint decision; True ends training
    """
    config = OmegaConf.load(config_path)
    if overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(overrides))
        
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(config)}")
    
    seed = config.general.get('seed', 42)
    set_seed(seed)
    
    logging.basicConfig(level=logging.INFO)

    ckpt_metric, ckpt_k = get_checkpoint_metric(config, section='sasrec')  # fails before any data is loaded
    checkpoint_metric = f"{ckpt_metric}@{ckpt_k}"  # checkpoint key and log name, e.g. 'ndcg@10'

    device_str = config.general.get('device', None)
    if device_str is not None:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # config values
    sc = config.sasrec
    hidden_dim = sc.hidden_dim
    num_blocks = sc.num_blocks
    num_heads = sc.num_heads
    max_seq_len = get_max_history_len(config, 'sasrec')
    dropout = sc.dropout
    batch_size = sc.batch_size
    lr = sc.learning_rate
    num_epochs = sc.num_epochs
    eval_epoch_interval = sc.get('eval_epoch_interval', DEFAULT_EVAL_EPOCH_INTERVAL)
    num_workers = getattr(sc, 'num_workers', 0)

    # weights & biases
    use_wandb = config.general.get('use_wandb', False)
    if use_wandb:
        wandb_login()
        wandb_init(config, project=config.general.get('wandb_project_sasrec', 'sasrec-benchmark'),
                   job_type="sasrec-train")

    # general.run_name and general.recommender_model_dir are set by the search driver
    model_dir = config.general.get('recommender_model_dir', os.path.join('models', 'sasrec'))
    # datasets without a category (Onion) are named by the dataset
    model_id = config.general.get('run_name', None) or \
        get_run_name(fallback=f"sasrec-{config.data.get('category', config.data.dataset)}")
    logger.info(f"SASRec run name: {model_id}")

    # data
    sequences, num_users, num_items = load_sequences(config)
    logger.info(f"Loaded {num_users} users, {num_items} items")

    # the same rows, sampler and input window as the SID models, on the identity table
    train_ds = SemanticIDSequenceDataset(sequences, identity_ids(num_items), mode='train')
    eval_ds = SemanticIDSequenceDataset(sequences, identity_ids(num_items), mode='eval')
    g = get_seeded_generator(seed)
    persistent_workers = num_workers > 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=partial(sasrec_train_collate_fn, max_len=max_seq_len), num_workers=num_workers,
        persistent_workers=persistent_workers, generator=g, worker_init_fn=seed_worker
    )
    eval_loader = DataLoader(
        eval_ds, batch_size=batch_size, shuffle=False,
        collate_fn=partial(sasrec_eval_collate_fn, max_len=max_seq_len), num_workers=num_workers,
        persistent_workers=persistent_workers, generator=g, worker_init_fn=seed_worker
    )

    # model
    model = SASRec(
        num_items=num_items,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        num_heads=num_heads,
        max_seq_len=max_seq_len,
        dropout=dropout,
    ).to(device)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    if use_wandb:
        wandb.watch(model, log="all")

    # optimizer: beta2 0.98 as in the official SASRec code; the paper names only Adam
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98))

    # resume
    start_epoch = 0
    best_metric = 0.0
    global_step = 0  # optimizer steps so far

    if resume_path:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        global_step = start_epoch * len(train_loader)
        best_metric = checkpoint.get(checkpoint_metric, 0.0)
        if checkpoint_metric not in checkpoint:
            logger.info(f"Checkpoint holds no value for {checkpoint_metric}. Resetting best metric to 0.0.")
        logger.info(f"Resumed from epoch {start_epoch}, best {checkpoint_metric}={best_metric:.4f}")

    k_list = VALIDATION_K_LIST
    user_items = training_items_per_user(sequences['train'])
    # own generators, so the logged validation loss does not shift the training stream
    train_negative_rng = torch.Generator().manual_seed(seed)

    def negatives(batch, generator):
        """Negatives of a batch, drawn outside each row's S^u (empty for users without training rows)."""
        seen = [user_items.get(user, frozenset()) for user in batch['user_ids'].tolist()]
        return sample_negatives(batch['pos_seq'], num_items, seen, generator).to(device)

    # training loop
    stop = False  # set by on_validation
    for epoch in range(start_epoch, num_epochs):
        model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch in pbar:
            item_seq = batch['item_seq'].to(device)
            # the target at the last position, 0 elsewhere
            pos_items = batch['pos_seq'].to(device)

            neg_items = negatives(batch, train_negative_rng)

            optimizer.zero_grad()
            loss = model.compute_loss(item_seq, pos_items, neg_items)
            loss.backward()
            optimizer.step()
            global_step += 1

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        log_dict = {'train_loss': avg_loss, 'epoch': epoch}

        # compute eval loss; reseeded every epoch, so every epoch uses the same validation negatives
        eval_negative_rng = torch.Generator().manual_seed(seed)
        model.eval()
        eval_loss = 0.0
        eval_batches = 0
        with torch.no_grad():
            for batch in eval_loader:
                item_seq = batch['item_seq'].to(device)
                pos_items = batch['pos_seq'].to(device)
                neg_items = negatives(batch, eval_negative_rng)
                loss = model.compute_loss(item_seq, pos_items, neg_items)
                eval_loss += loss.item()
                eval_batches += 1
        avg_eval_loss = eval_loss / eval_batches if eval_batches > 0 else 0.0
        log_dict['eval_loss'] = avg_eval_loss

        logger.info(f"Epoch {epoch+1}: Train Loss: {avg_loss:.4f} | Eval Loss: {avg_eval_loss:.4f}")

        # every eval_epoch_interval epochs and on the last epoch; a fixed budget, no early stopping
        if (epoch + 1) % eval_epoch_interval == 0 or (epoch + 1) == num_epochs:
            report = compute_metrics(model, eval_loader, device, k_list)
            metrics = {f'{name}@{k}': report[name][k] for name in ('recall', 'ndcg') for k in k_list}
            log_dict.update(metrics)
            logger.info(" | ".join(f"{key}={value:.4f}" for key, value in metrics.items()))

            # keep the best checkpoint; a tie keeps the earlier one
            current_metric = report[ckpt_metric][ckpt_k]
            if current_metric > best_metric:
                best_metric = current_metric
                if getattr(config.general, 'save_model', True):
                    os.makedirs(model_dir, exist_ok=True)
                    save_path = os.path.join(model_dir, f'{model_id}_best.pt')
                    save_checkpoint(model, optimizer, None, None, epoch, current_metric, save_path, checkpoint_metric)
                    logger.info(f"New best {checkpoint_metric} ({current_metric:.4f}), saved to {save_path}")

            if on_validation is not None:
                record = validation_record(epoch + 1, global_step, report['recall'], report['ndcg'],
                                           checkpoint_metric, best_metric)
                stop = stop_requested(on_validation, record)

        if use_wandb:
            wandb.log(log_dict)
        if stop:
            logger.info(f"Stop requested by on_validation at epoch {epoch + 1} (step {global_step}).")
            break

    logger.info("Training Finished.")
    logger.info(f"Best {checkpoint_metric}: {best_metric:.4f}")
    write_train_meta(config, model_id, model_dir)
    if use_wandb:
        wandb.finish()
