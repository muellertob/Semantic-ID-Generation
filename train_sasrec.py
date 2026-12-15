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
from data.protocols import check_sasrec_protocol
from data.sequence import (SemanticIDSequenceDataset, identity_ids, sasrec_eval_collate_fn,
                           sasrec_train_collate_fn)
from modules.sasrec.model import SASRec, sample_negatives
from train_seq2seq import VALIDATION_K_LIST
from utils.metrics import MetricAccumulator
from utils.wandb import get_run_name, wandb_login
from utils.seed import set_seed, seed_worker, get_seeded_generator

logger = logging.getLogger(__name__)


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


def run_training(config_path, resume_path=None, overrides=None):
    """
    Main SASRec training loop.

    Args:
        config_path: path to YAML config file
        resume_path: optional path to checkpoint for resuming
    """
    config = OmegaConf.load(config_path)
    if overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(overrides))
        
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(config)}")
    
    seed = config.general.get('seed', 42)
    set_seed(seed)
    
    logging.basicConfig(level=logging.INFO)

    check_sasrec_protocol(config)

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
    max_seq_len = sc.max_seq_len
    dropout = sc.dropout
    batch_size = sc.batch_size
    lr = sc.learning_rate
    num_epochs = sc.num_epochs
    num_workers = getattr(sc, 'num_workers', 0)

    # weights & biases
    use_wandb = config.general.get('use_wandb', False)
    if use_wandb:
        wandb_login()
        wandb.init(
            project=config.general.get('wandb_project_sasrec', 'sasrec-benchmark'),
            config=OmegaConf.to_container(config, resolve=True),
            resume="never"
        )

    model_id = get_run_name(fallback=f"sasrec-{config.data.category}")
    logger.info(f"SASRec run name: {model_id}")

    # data
    sequences, num_users, num_items = load_sequences(config)
    logger.info(f"Loaded {num_users} users, {num_items} items")

    # the same rows, sampler and input window as the SID models, on the identity table
    train_ds = SemanticIDSequenceDataset(sequences, identity_ids(num_items), mode='train')
    eval_ds = SemanticIDSequenceDataset(sequences, identity_ids(num_items), mode='eval')
    g = get_seeded_generator(seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=partial(sasrec_train_collate_fn, max_len=max_seq_len), num_workers=num_workers,
        generator=g, worker_init_fn=seed_worker
    )
    eval_loader = DataLoader(
        eval_ds, batch_size=batch_size, shuffle=False,
        collate_fn=partial(sasrec_eval_collate_fn, max_len=max_seq_len), num_workers=num_workers,
        generator=g, worker_init_fn=seed_worker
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

    # optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # resume
    start_epoch = 0
    best_recall5 = 0.0
    patience_counter = 0
    patience = 15 

    if resume_path:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_recall5 = checkpoint.get('best_recall5', 0.0)
        patience_counter = checkpoint.get('patience_counter', 0)
        logger.info(f"Resumed from epoch {start_epoch}, best recall@5={best_recall5:.4f}")

    k_list = VALIDATION_K_LIST

    # training loop
    for epoch in range(start_epoch, num_epochs):
        model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch in pbar:
            item_seq = batch['item_seq'].to(device)
            # the target at the last position, 0 elsewhere
            pos_items = batch['pos_seq'].to(device)

            # sample negatives
            neg_items = sample_negatives(pos_items, num_items).to(device)

            optimizer.zero_grad()
            loss = model.compute_loss(item_seq, pos_items, neg_items)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        log_dict = {'train_loss': avg_loss, 'epoch': epoch}

        # compute eval loss
        model.eval()
        eval_loss = 0.0
        eval_batches = 0
        with torch.no_grad():
            for batch in eval_loader:
                item_seq = batch['item_seq'].to(device)
                pos_items = batch['pos_seq'].to(device)
                neg_items = sample_negatives(pos_items, num_items).to(device)
                loss = model.compute_loss(item_seq, pos_items, neg_items)
                eval_loss += loss.item()
                eval_batches += 1
        avg_eval_loss = eval_loss / eval_batches if eval_batches > 0 else 0.0
        log_dict['eval_loss'] = avg_eval_loss

        logger.info(f"Epoch {epoch+1}: Train Loss: {avg_loss:.4f} | Eval Loss: {avg_eval_loss:.4f}")

        # compute metrics every 5 epochs
        if (epoch + 1) % 5 == 0:
            report = compute_metrics(model, eval_loader, device, k_list)
            metrics = {f'{name}@{k}': report[name][k] for name in ('recall', 'ndcg') for k in k_list}
            log_dict.update(metrics)

            logger.info(f"Recall@5={metrics.get('recall@5', 0):.4f} | NDCG@5={metrics.get('ndcg@5', 0):.4f}")

            # early stopping check
            current_recall5 = metrics.get('recall@5', 0.0)
            if current_recall5 > best_recall5:
                best_recall5 = current_recall5
                patience_counter = 0

                if getattr(config.general, 'save_model', True):
                    os.makedirs('models/sasrec', exist_ok=True)
                    save_path = f'models/sasrec/{model_id}_best.pt'
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'epoch': epoch,
                        'best_recall5': best_recall5,
                        'patience_counter': patience_counter,
                        'config': OmegaConf.to_container(config),
                    }, save_path)
                    logger.info(f"New best Recall@5 ({current_recall5:.4f})! Model saved to {save_path}")
            else:
                patience_counter += 1
                logger.info(f"No improvement in Recall@5 for {patience_counter} evaluations.")
                if patience_counter >= patience:
                    logger.info(f"Early stopping triggered. Recall@5 hasn't improved for {patience} evaluations.")
                    if use_wandb:
                        wandb.log(log_dict)
                    break

        if use_wandb:
            wandb.log(log_dict)

    logger.info("Training Finished.")
    logger.info(f"Best Recall@5: {best_recall5:.4f}")
    if use_wandb:
        wandb.finish()
