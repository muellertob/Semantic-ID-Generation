import logging
import argparse
import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
import os
import json
from functools import partial

from modules.recommender import TigerSeq2Seq
from data.factory import load_sequences
from data.protocols import get_split_config
from data.semids_checks import check_semids
from data.sequence import SemanticIDSequenceDataset, collate_fn, get_max_history_len
from train_seq2seq import compute_metrics
from utils.seed import set_seed, seed_worker, get_seeded_generator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TEST_K_LIST = [5, 10, 20]  # k values of the test metrics, for every model


def _metrics_dict(recall, ndcg):
    """Flat {'Recall@k': ..., 'NDCG@k': ...} dict as stored in the meta JSON."""
    out = {}
    for k in recall:
        out[f"Recall@{k}"] = float(recall[k])
        out[f"NDCG@{k}"] = float(ndcg[k])
    return out

def build_meta(report, protocol):
    """
    Meta JSON of one evaluated split, built from a MetricAccumulator report.

    'metrics' and 'hierarchical' (read by run_experiments.py) hold the main result: per-user
    averages under gts, row averages under loo (one row per user there). gts adds the
    per-target and last-target averages and the counts.
    """
    hierarchical = {k: float(v) for k, v in report['hierarchical'].items()}
    if protocol == 'gts':
        meta = {
            "metrics": _metrics_dict(report['recall_user'], report['ndcg_user']),
            "hierarchical": {k: float(v) for k, v in report['hierarchical_user'].items()},
            "hierarchical_per_target": hierarchical,
            "metrics_per_target": _metrics_dict(report['recall'], report['ndcg']),
            "metrics_last": _metrics_dict(report['recall_last'], report['ndcg_last']),
        }
    else:
        meta = {
            "metrics": _metrics_dict(report['recall'], report['ndcg']),
            "hierarchical": hierarchical,
        }
    if 'seen_at_k' in report:
        meta["seen_at_k"] = {str(k): float(v) for k, v in report['seen_at_k'].items()}
    if 'users_with_seen_at_k' in report:
        meta["users_with_seen_at_k"] = {str(k): float(v) for k, v in report['users_with_seen_at_k'].items()}
    if protocol == 'gts':
        meta["counts"] = {"num_users": int(report['num_users']), "num_rows": int(report['total_samples'])}
    return meta

def build_test_meta(report, protocol):
    """
    Meta JSON of a test run: build_meta of the test split and, under 'gts', meta['cold'] for the
    cold test split (counts only, no metrics, when it is empty).

    Args:
        report: callable split name -> MetricAccumulator report of that split
        protocol: the split protocol ('loo' or 'gts')
    """
    meta = build_meta(report('test'), protocol)
    if protocol == 'gts':
        cold = report('test_cold')
        meta["cold"] = (build_meta(cold, protocol) if cold['total_samples'] > 0
                        else {"counts": {"num_users": 0, "num_rows": 0}})
    return meta

def write_meta_json(config, meta):
    """Writes the meta to general.meta_json if the config sets it."""
    if config.general.get('meta_json', None):
        os.makedirs(os.path.dirname(config.general.meta_json), exist_ok=True)
        with open(config.general.meta_json, 'w') as f:
            json.dump(meta, f)

def run_testing(config_path, semantic_ids_path, model_path, overrides=None):
    """
    Test TIGER Seq2Seq model on the test split.
    """
    config = OmegaConf.load(config_path)
    OmegaConf.set_struct(config, False)
    if overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(overrides))
        
    seed = config.general.get('seed', 42)
    set_seed(seed)
        
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(config)}")
    device_str = config.general.get('device', None)
    if device_str is not None:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    
    logger.info(f"Using device: {device}")
    
    # load semantic IDs
    logger.info(f"Loading Semantic IDs from {semantic_ids_path}")
    if not os.path.exists(semantic_ids_path):
        raise FileNotFoundError(f"Semantic IDs file not found at {semantic_ids_path}")
        
    semids_data = torch.load(semantic_ids_path, map_location='cpu', weights_only=False)
    semantic_ids = semids_data['semantic_ids'] # [num_items, codebook_layers]
    
    logger.info(f"Loaded Semantic IDs with shape: {semantic_ids.shape}")
    
    # Auto-extract sid_type from metadata, fallback to config general.sid_type
    if 'sid_type' in semids_data:
        extracted_sid_type = semids_data['sid_type']
    elif 'config' in semids_data and semids_data['config'].general.get('sid_type', None):
        extracted_sid_type = semids_data['config'].general.sid_type
    else:
        extracted_sid_type = "Unknown"
        
    logger.info(f"Resolved Semantic ID Type: {extracted_sid_type}")
 
    # load sequential data
    split_config = get_split_config(config)
    protocol = split_config.protocol
    logger.info(f"Loading User History Data (Test Split, protocol={protocol})...")
    sequences, num_users, num_items = load_sequences(config)
    logger.info(f"Loaded history for {num_users} users and {num_items} items")
    check_semids(semids_data, config, num_items)
    
    num_workers = config.seq2seq.get('num_workers', 0)
    persistent_workers = (num_workers > 0)
    
    # uses smaller batch size to increase throughput and avoid OOM during beam search
    metric_batch_size = max(1, config.seq2seq.get('batch_size', 256) // 2)
    logger.info(f"Using Metrics Batch Size = {metric_batch_size}")
    
    test_collate_fn = partial(collate_fn, max_len=get_max_history_len(config))
    
    g = get_seeded_generator(seed)
    
    def make_loader(split):
        dataset = SemanticIDSequenceDataset(
            history_data=sequences,
            semantic_ids=semantic_ids,
            mode=split
        )
        return DataLoader(
            dataset,
            batch_size=metric_batch_size,
            shuffle=False,
            collate_fn=test_collate_fn,
            num_workers=num_workers,
            persistent_workers=persistent_workers,
            generator=g,
            worker_init_fn=seed_worker
        )
    
    # initialize model
    model = TigerSeq2Seq(
        codebook_layers=config.seq2seq.get('codebook_layers', 3),
        codebook_size=config.seq2seq.get('codebook_size', 256),
        user_tokens=config.seq2seq.get('user_tokens', 0),
        d_model=config.seq2seq.get('d_model', 128),
        d_kv=config.seq2seq.get('d_kv', 64),
        d_ff=config.seq2seq.get('d_ff', 1024),
        num_layers=config.seq2seq.get('num_layers', 4),
        num_heads=config.seq2seq.get('num_heads', 6),
        dropout=config.seq2seq.get('dropout', 0.1),
        activation_fn=config.seq2seq.get('activation_fn', "relu")
    )
    model.to(device)
    
    # register the codebooks for constrained generation
    model.set_codebooks(semantic_ids.to(device))
    
    # load model checkpoint
    logger.info(f"Loading trained model from: {model_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
        
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    
    # strip "_orig_mod." prefix if the model was compiled during training but is being loaded into a raw model
    if any(k.startswith('_orig_mod.') for k in state_dict.keys()):
        logger.info("Stripping '_orig_mod.' prefix from saved state dict keys...")
        state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
        
    model.load_state_dict(state_dict)
        
    logger.info("Starting Evaluation on Test Set...")

    k_list = TEST_K_LIST
    meta = build_test_meta(lambda split: compute_metrics(model, make_loader(split), device, k_list=k_list),
                           protocol)
    avg_recall = {k: meta["metrics"][f"Recall@{k}"] for k in k_list}
    avg_ndcg = {k: meta["metrics"][f"NDCG@{k}"] for k in k_list}
    avg_hierarchical = meta["hierarchical"]
    
    logger.info("Evaluation Results:")
    for k in k_list:
        logger.info(f"Recall@{k}: {avg_recall[k]:.4f}")
        logger.info(f"NDCG@{k}:   {avg_ndcg[k]:.4f}")
        
    logger.info("Hierarchical Results:")
    for key, val in avg_hierarchical.items():
        logger.info(f"{key}: {val:.4f}")
    
    if "seen_at_k" in meta:
        logger.info(f"Seen items in top-k slots: {meta['seen_at_k']} | users with a seen item in top-k: {meta.get('users_with_seen_at_k')}")
    
    if "cold" in meta:
        logger.info(f"Cold test results: {meta['cold'].get('metrics', meta['cold']['counts'])}")
    write_meta_json(config, meta)

    return avg_recall, avg_ndcg, avg_hierarchical

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test TIGER Seq2Seq Model")
    parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    parser.add_argument('--semids', type=str, required=True, help='Path to generated Semantic IDs (.pt file)')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model checkpoint')
    args, overrides = parser.parse_known_args()
    
    run_testing(args.config, args.semids, args.model_path, overrides)
