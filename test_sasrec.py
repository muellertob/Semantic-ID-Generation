"""
SASRec testing script.

Evaluates a trained SASRec model on the test split (and, under the global temporal split, on
the cold test split) with the evaluation of the SID models: same rows, input window, metrics and
meta JSON layout (utils/meta_json.py).

Usage:
    python main.py test-sasrec --config config/config_amazon_sasrec.yaml --model_path models/<id>.pt
"""
import logging
import os
from functools import partial

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from data.factory import load_sequences
from data.protocols import check_sasrec_protocol, get_split_config
from data.sequence import SemanticIDSequenceDataset, identity_ids, sasrec_eval_collate_fn
from modules.sasrec.model import SASRec
from train_sasrec import compute_metrics
from utils.meta_json import build_test_meta, write_meta_json
from utils.metrics import TEST_K_LIST
from utils.seed import set_seed

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def evaluate_test_splits(model, sequences, num_items, max_len, protocol, device, batch_size=128):
    """The meta of build_test_meta, for SASRec."""
    def report(split):
        dataset = SemanticIDSequenceDataset(sequences, identity_ids(num_items), mode=split)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=partial(sasrec_eval_collate_fn, max_len=max_len))
        return compute_metrics(model, loader, device, TEST_K_LIST)

    return build_test_meta(report, protocol)


def run_testing(config_path, model_path, overrides=None):
    """
    Test SASRec model on the test split.
    """
    config = OmegaConf.load(config_path)
    if overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(overrides))
        
    # Set seed for reproducibility
    seed = config.general.get('seed', 42)
    set_seed(seed)
        
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(config)}")
    check_sasrec_protocol(config)
    device_str = config.general.get('device', None)
    if device_str is not None:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    sc = config.sasrec
    hidden_dim = sc.hidden_dim
    num_blocks = sc.num_blocks
    num_heads = sc.num_heads
    max_seq_len = sc.max_seq_len
    dropout = sc.dropout

    # data
    sequences, num_users, num_items = load_sequences(config)
    logger.info(f"Loaded {num_users} users, {num_items} items")

    # model
    model = SASRec(
        num_items=num_items,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        num_heads=num_heads,
        max_seq_len=max_seq_len,
        dropout=dropout,
    ).to(device)

    # Load checkpoint
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    logger.info(f"Loaded model from {model_path}")

    logger.info("Starting evaluation on the test splits...")
    meta = evaluate_test_splits(model, sequences, num_items, max_seq_len,
                                get_split_config(config).protocol, device, sc.batch_size)
    logger.info(f"Test results: {meta['metrics']}")

    write_meta_json(config, meta)

    return meta


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test SASRec Model")
    parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model checkpoint')
    args, overrides = parser.parse_known_args()

    run_testing(args.config, args.model_path, overrides=overrides)
