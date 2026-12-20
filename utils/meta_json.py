"""
Meta JSON of a test run, shared by the SID and SASRec test scripts: one layout for every model.
"""
import json
import os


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
