# Semantic-ID Generation Project Context

This document serves as a context guide for AI agents and developers working on this project. It outlines the architecture, workflow, developer commands, and style guidelines of the Semantic-ID Generation system.

## Project Overview

**Goal:** Generate "Semantic IDs" for items in a recommender system. These IDs are tuples of discrete integers that hierarchically represent the item's content/embedding, used for "Generative Retrieval".

**Core Architecture:**
- **RQ-VAE:** A Variational Autoencoder that uses Residual Quantization (multiple codebooks) to encode items into a sequence of discrete IDs. Supports **STE** and **Gumbel Softmax** quantization, with **L2** and **Cosine** distance metrics.
- **FSQ:** Finite Scalar Quantization, an alternative to VQ that uses predefined discrete boundary mapping instead of learned codebooks, enabling gradient bypass without auxiliary losses.
- **RQ-KMeans:** Lightweight alternative: residual K-Means clustering without neural training. No gradient, directly fits on embeddings.
- **TIGER:** T5-based Seq2Seq model for generative recommendation using SIDs.
- **SASRec:** Self-Attentive Sequential Recommendation baseline (decoder-only Transformer on raw item IDs).

---

## Environment Setup

Before running any commands or tests, ensure you are using the correct Conda environment defined in `environment.yml`:
```bash
conda activate semantic-id-generation
```
Alternatively, prefix your commands with `conda run -n semantic-id-generation `.

## Developer Commands

### 1. Training & ID Generation Commands (`main.py`)
All main workflows are orchestrated via `main.py`. Any config parameter can be overridden at the end of the command using dot-list format (e.g., `model.latent_dimension=128`).

* **Train Quantizer (FSQ, ResidualFSQ, RQ-VAE):**
  ```bash
  python main.py train-quantizer --config config/<config_file>.yaml [override.key=value ...]
  ```
* **Train RQ-KMeans (Alternative SID method):**
  ```bash
  python main.py train-rqkmeans --config config/<config_file>.yaml [override.key=value ...]
  ```
* **Generate Semantic IDs (from RQ-VAE):**
  ```bash
  python main.py generate-ids --config config/<config_file>.yaml --model_path models/<model_id>.pt [--output_path <path>] [--batch_size <size>]
  ```
* **Train Seq2Seq (TIGER):**
  ```bash
  python main.py train-seq2seq --config config/<config_file>.yaml --semids outputs/semids.pt [--resume <ckpt>] [--warmup_steps N] [override.key=value ...]
  ```
* **Test Seq2Seq (TIGER):**
  ```bash
  python main.py test-seq2seq --config config/<config_file>.yaml --semids outputs/semids.pt --model_path models/<tiger_id>.pt [override.key=value ...]
  ```
* **Train SASRec Baseline:**
  ```bash
  python main.py train-sasrec --config config/<config_file>.yaml [--resume <ckpt>] [override.key=value ...]
  ```
* **Test SASRec Baseline:**
  ```bash
  python main.py test-sasrec --config config/<config_file>.yaml --model_path models/<sasrec_id>.pt [override.key=value ...]
  ```

### 2. Other Executable Scripts
* **Multi-seed experiments (quantizer → SIDs → TIGER, several seeds):**
  ```bash
  python run_experiments.py --seeds 42,7,99 [--dataset toys|music4all_onion] [--gpu-main N] [--gpu-quantizer N] [--no-parallel] [--dry-run] [--outputs-dir outputs] [--models-dir models] [--reuse-semids <outputs folder>]
  ```
  `--reuse-semids` skips Stage 1 and trains Stage 2 on an earlier run's SIDs (copies its `semids.pt` and quantizer/generate meta JSONs into `--outputs-dir`, which must differ). Subprocesses call `python`, so run it inside the project environment.
  Writes per-run `*_meta.json`, configs and logs under `<outputs-dir>/experiments/`, SIDs under `<outputs-dir>/<variant>_seed_<s>/`, W&B runs under `<outputs-dir>/wandb/runs/`, and checkpoints under `<models-dir>/{quantizer,rqkmeans,recommender}/` (defaults `outputs`, `models`; use a fresh pair such as `outputs_toys_v2_100k`, `models_toys_v2_100k` so a new run cannot overwrite old results). Report and thesis numbers are aggregated by `../analysis/scripts/aggregate.py` from `outputs_*/experiments/*_meta.json`.
  Server procedure (sync, launch in tmux, monitor, restart caveats: `run_experiments.py` has no skip-finished logic): `../knowledge/runbooks/server_experiments.md`.
* **Evaluate Naive Baselines:**
  ```bash
  python test_naive_baselines.py --config config/<config_file>.yaml --semids outputs/semids.pt
  ```

### 3. Test Commands
Tests are managed using `pytest`. Configuration options are defined in `pyproject.toml`.
* **Run all tests:** `pytest`
* **Run fast tests (exclude slow tests):** `pytest -m "not slow"`
* **Run unit tests:** `pytest tests/unit/`
* **Run integration tests:** `pytest tests/integration/`
* **Run a specific test file:** `pytest tests/unit/data/test_augmentation.py`

---

## Code Style & Guidelines

* **Formatting:** Follow standard PEP 8 guidelines. Use consistent 4-space indentation.
* **Naming Conventions:**
  * Files, variables, and functions: `snake_case` (e.g., `train_seq2seq.py`, `learning_rate`).
  * Classes: `CamelCase` (e.g., `RQ_VAE`, `TigerSeq2Seq`).
* **Imports Order:**
  1. Standard library imports (e.g., `os`, `logging`, `json`, `argparse`).
  2. Third-party library imports (e.g., `torch`, `omegaconf`, `wandb`, `tqdm`).
  3. Local module imports (e.g., `from modules.rqvae import RQ_VAE`).
* **Logging & Error Handling:** Use Python's built-in `logging` module (`logger.info`, `logger.error`) rather than `print()` statements for diagnostic messages.
* **Resuming Runs:** Resuming is highly configurable. When resuming training, verify if configuration parameters like `resume_optimizer` or `early_stopping` need to be modified in the overrides or configuration files.

---

## Directory Structure

- **Root Scripts:** `main.py` (CLI), `run_experiments.py` (multi-seed driver), `train_quantizer.py`, `train_rqkmeans.py`, `train_seq2seq.py`, `test_seq2seq.py`, `train_sasrec.py`, `test_sasrec.py`, `generate_semids.py`, `test_naive_baselines.py`.
- **`modules/`**: Package-based model implementations.
  - **`vae/`**: `model.py` with `QuantizedAutoEncoder`, the encoder-quantizer-decoder wrapper shared by the quantizers.
  - **`rqvae/`**: Core RQ-VAE SID generation.
    - `model.py`: Main `RQ_VAE` class.
    - `networks.py`: Encoder & Decoder (MLP architectures).
    - `quantization.py`: RVQ logic and `QuantizeLoss`.
    - `scheduler.py`: Temperature annealing strategies for Gumbel-Softmax.
  - **`rqkmeans/`**: RQ-KMeans (non-neural SID baseline).
    - `model.py`: `RQKMeans` class.
    - `kmeans.py`: `BatchKMeans` implementation.
  - **`fsq/`**: Finite Scalar Quantization integration.
    - `model.py`: `FSQ_AutoEncoder` chunking embeddings for flat tokenization.
    - `quantization.py`: `FSQ` and `ResidualFSQ` discrete projection logic.
  - **`recommender/`**: Generative Recommendation logic.
    - `seq2seq.py`: `TigerSeq2Seq` (T5-based TIGER).
  - **`sasrec/`**: Sequential recommendation baseline.
    - `model.py`: `SASRec` decoder-only Transformer.
- **`schemas/`**: Typed output schemas (`vae.py`: `VaeOutput`; `quantization.py`: `QuantizeOutput`, `QuantizeForwardMode`, `QuantizeDistance`).
- **`plotting/`**: Plotting utilities (`plot.py`).
- **`data/`**: Data loading and preprocessing: `amazon_data.py` (`AmazonReviews`: item features and embeddings), `amazon_interactions.py` (reader of the P5 interaction files), `protocols.py` (split protocols, `SplitConfig`), `semids_checks.py` (checks that a semids file fits the dataset and split protocol of a run), `split_cache.py` (split cache), `sequence.py` (datasets and collate functions), `loader.py`, `factory.py`, `ml1m.py`, `schemas.py`, `preprocessing.py`.
- **`utils/`**: Helper scripts (`wandb.py`, `metrics.py` (`MetricAccumulator`, validation and test k lists), `checkpoint.py` (checkpoint metric, eval interval, `save_checkpoint`), `meta_json.py` (test meta JSON), `model_id_generation.py`, `sid_evaluation.py`, `seed.py`: `set_seed` for reproducible runs). Both the seq2seq and SASRec scripts import these shared pieces from here.
- **`tests/`**: Unit and integration tests (`tests/unit/`, `tests/integration/`).
- **`config/`**: YAML configuration files.
- **`models/`**: Trained model checkpoints (`.pt`).
- **`outputs/`**: Generated Semantic IDs (`semids.pt`) and, from `run_experiments.py`, `experiments/` (meta JSONs, configs).
- **`models_beauty_v2/`, `models_toys/`, `outputs_beauty_v2/`, `outputs_toys/`**: finished multi-seed runs per dataset (Beauty = the September rerun `*_beauty_v2`). Each `outputs_*/experiments/` holds the `*_meta.json` files that `../analysis/scripts/aggregate.py` reads. `models_beauty/` and `outputs_beauty/` are the superseded July runs: never read them.
- **Git-ignored, local only** (see `.gitignore`): `dataset/`, `models*/`, `outputs*/`, `notebooks/` (exploratory SID-analysis notebooks, e.g. `sid_analysis.py`, `check_utilization.py`), `experiments/` (separator-token seq2seq experiments), `wandb/`, console logs (`*.log`), `scratch_*/`, `.claude/`. The report/thesis marimo notebooks live in `../analysis/notebooks/`.

---

## Data: evaluation protocols and sequence rows

* **Protocol config:** `data.split_protocol` (`loo` default, or `gts`) and, under `gts`, `data.gts_q_test` / `data.gts_q_val` (0.9). Read them only through `data.protocols.get_split_config(config)` (a frozen `SplitConfig`), which holds the defaults and validates the values.
* **Row layout and protocol rules:** the row layout of every split is in the module docstring of `data/protocols.py`, the rules of each protocol in the docstrings of `build_loo_split` and `build_gts_split` (pure functions of `(user_id, items, times)` sequences). Splits: `loo` has `train`, `eval`, `test`; `gts` adds `test_cold`.
* **Model input length** is set in one place: `collate_fn(batch, max_len)` in `data/sequence.py` takes the last `max_len` items of a row's history (`<section>.max_history_len`, read by `get_max_history_len(config, section)` with one default of 20: `seq2seq` for the SID models, `sasrec` for `sasrec_train_collate_fn` / `sasrec_eval_collate_fn`). Stored rows and cache keys carry no history length.
* **Split cache:** `data/split_cache.py` `load_or_build_split` builds a split from the raw files once and stores it as `dataset/amazon/processed/split_<category>_loo.pt` or `split_<category>_gts_q<q_test>-<q_val>.pt`. The file holds a meta (`FORMAT_VERSION`, protocol, quantiles, `num_items`, md5 of the item-id permutation); a mismatch raises and asks to delete the file. Bump `FORMAT_VERSION` when split rules or layout change. `data/loader.py` `load_amazon_split` / `load_amazon_sequences` / `load_amazon` are the entry points.
* **Adding a dataset:** write a reader that returns `[(user_id, model_item_ids, times_or_None), ...]` in chronological order (see `data/amazon_interactions.py`; `times` only needed for `gts`), and a loader function that calls `load_or_build_split(name, split_config, processed_dir, read_sequences, id_permutation, num_items)` with its own cache folder. Protocols, datasets and collate functions need no change.

---

## Key Technical Details

- **Input:** High-dimensional vectors (e.g., T5 text embeddings).
- **Latent Space:** Hierarchical discrete codes (e.g., `[45, 12, 255]`).
- **Loss:** The reconstruction error (`model.loss_type`: `mse` or `l1`) is summed over the input dimensions per item and averaged over the batch (TIGER's squared norm), for every neural quantizer. Its target is the normalized input (BatchNorm + L2 when `model.normalize_inputs`); the reconstruction itself is not normalized.
- **Decoder:** No `Sigmoid` output activation to support full dynamic range.
- **SID Evaluation:** `utils/sid_evaluation.py` provides `compute_utilisation` (per-layer codebook usage and perplexity; the returned dict key is still named `coverage`, the project term is "codebook usage").
- **Schemas:** `schemas/vae.py` defines the `VaeOutput` dataclass (loss, reconstruction loss, quantization loss, a `metrics` dict for diagnostics).

## TIGER / Seq2Seq Architecture

The `modules/recommender/seq2seq.py` file implements the **TIGER** architecture using a **T5 backbone**.
- **Generative Retrieval:** Predicts next item SIDs autoregressively based on user history.
- **Unified Vocabulary:** Manages offsets to map Semantic IDs, Collision Tokens and (optionally) user tokens into a single embedding space.
- **User tokens:** `seq2seq.user_tokens` is the number of user token slots; a raw user id is hashed to a slot (id mod slots) and prepended to the encoder input. `0` (the default) switches them off: no user token in the input, no user rows in the vocabulary. Batches still carry `user_ids` for the per-user metrics.
- **Continuous Generation:** No EOS token — flexible Recommendation@K via item-based generation.

## SASRec Baseline

The `modules/sasrec/model.py` file implements **SASRec** as a non-generative retrieval baseline.
- Decoder-only Transformer on raw item ID sequences (pre-norm, causal self-attention).
- Shared item embedding for prediction (BCE loss with per-position negative sampling).
