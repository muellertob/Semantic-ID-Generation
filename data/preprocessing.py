"""
Shared preprocessing utilities used across dataset classes.
"""
import torch
import polars as pl
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Normalize, Pooling, Transformer
from transformers import AutoTokenizer, T5EncoderModel
from tqdm import tqdm
from typing import List

from data.schemas import FUT_SUFFIX


def _masked_mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool token embeddings, ignoring padding positions.

    Args:
        hidden:          (B, seq_len, D) last hidden states from the encoder.
        attention_mask:  (B, seq_len)    1 for real tokens, 0 for padding.

    Returns:
        (B, D) mean embedding per sequence.
    """
    mask = attention_mask.unsqueeze(-1).float()          # (B, seq_len, 1)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


def encode_text_embeddings(text_feat) -> torch.Tensor:
    """Encode text strings into raw (unnormalized) embeddings via sentence-t5-base."""
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    model_name = "sentence-transformers/sentence-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoder = T5EncoderModel.from_pretrained(model_name).to(device).eval()

    texts = list(text_feat)
    all_embeddings = []

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), 64), desc="Encoding text features"):
            batch = texts[i : i + 64]
            encoded = tokenizer(
                batch,
                max_length=128, # sufficient as item descriptions are not included 
                padding="max_length",
                truncation=True,
                add_special_tokens=True,
                return_tensors="pt",
            ).to(device)
            hidden = encoder(**encoded).last_hidden_state          # (B, seq_len, 768)
            embeddings = _masked_mean_pool(hidden, encoded["attention_mask"])
            all_embeddings.append(embeddings.cpu())

    return torch.cat(all_embeddings, dim=0)


def encode_with_sentence_transformer(texts, model_name, revision):
    """
    Last-token embeddings of texts from a sentence-transformers model, before its Normalize module.

    The model at the given revision must be Transformer -> Pooling (last token) -> Normalize;
    Normalize is dropped so the stored vectors keep their length; normalization is left to the
    configured input normalization (data.input_normalization, model.normalize_inputs). Weights
    are loaded as float32 and no prompt is added (the model's document prompt is empty).

    Returns:
        (len(texts), d) float32 tensor on the CPU; row i is text i.

    Raises:
        ValueError: if the model has another module pipeline.
    """
    loaded = SentenceTransformer(model_name, revision=revision, model_kwargs={"dtype": torch.float32})
    modules = list(loaded)
    expected = (len(modules) == 3 and isinstance(modules[0], Transformer)
                and isinstance(modules[1], Pooling) and modules[1].get_config_dict()["pooling_mode"] == "lasttoken"
                and isinstance(modules[2], Normalize))
    if not expected:
        got = [f"Pooling ({m.get_config_dict()['pooling_mode']})" if isinstance(m, Pooling) else type(m).__name__
               for m in modules]
        raise ValueError(f"{model_name}@{revision}: expected Transformer -> Pooling (last token) -> Normalize, "
                         f"got {got}")
    model = SentenceTransformer(modules=modules[:2])
    return model.encode(list(texts), batch_size=32, convert_to_tensor=True).float().cpu()


def sequence_df_to_tensor_dict(df: pl.DataFrame, seq_cols: List[str]) -> dict:
    """
    Packs user interaction histories from a DataFrame into a tensor dict.

    Returns:
        col          Padded histories as (N, seq_len) tensor; list[list[int]] if lengths vary.
        col + '_fut' Leave-one-out target items as (N,) tensor.
        'userId'     User identifiers as (N,) tensor.
    """
    out = {}
    for col in seq_cols:
        lengths = df[col].list.len()
        if lengths.min() == lengths.max():
            out[col] = torch.tensor(df[col].to_list())
        else:
            out[col] = df[col].to_list()
        out[col + FUT_SUFFIX] = torch.tensor(df[col + FUT_SUFFIX].to_list())
    out["userId"] = torch.tensor(df["userId"].to_list())
    return out
