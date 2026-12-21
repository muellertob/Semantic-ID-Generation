"""
SASRec: Self-Attentive Sequential Recommendation.

Implementation of the paper architecture:
- Decoder-only Transformer on raw item ID sequences
- Pre-norm residual pattern with causal self-attention
- Shared item embedding for prediction (Eq. 6)
- BCE loss with per-position negative sampling
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sample_negatives(pos_items: torch.Tensor, num_items: int, user_items: list,
                     generator: torch.Generator = None) -> torch.Tensor:
    """
    One negative per target position, uniform over the items the user did not train on
    (j not in S^u, paper Sec. III-E; official sampler) and never the positive itself.

    Args:
        pos_items: [B, L] 1-based targets; 0 marks a position without loss (no negative)
        num_items: number of items, IDs 1..num_items
        user_items: per row, the set of the user's 1-based training items (S^u)
        generator: CPU random generator of the draws (default: the global one)

    Returns:
        [B, L] negatives, 0 where pos_items is 0.

    Raises:
        ValueError: if S^u and the positive cover every item.
    """
    neg_items = torch.zeros_like(pos_items)
    for row, col in pos_items.nonzero().tolist():
        positive, seen = pos_items[row, col].item(), user_items[row]
        if len(seen) + (positive not in seen) >= num_items:
            raise ValueError(f"no negative for row {row}: its training items and the positive "
                             f"cover all {num_items} items")
        negative = positive
        while negative == positive or negative in seen:
            negative = torch.randint(1, num_items + 1, (1,), generator=generator).item()
        neg_items[row, col] = negative
    return neg_items


class PointWiseFFN(nn.Module):
    """Two-layer position-wise feed-forward network (Section III-C)."""

    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.w1 = nn.Linear(hidden_dim, hidden_dim)
        self.w2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.dropout(F.relu(self.w1(x))))


class SelfAttention(nn.Module):
    """Self-attention of Eq. 3: Q, K, V from three d x d layers with bias, no output projection."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.num_heads = num_heads
        self.dropout = dropout
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """x: [B, L, d]; attn_mask: [B, 1, L, L], True = query may attend to key."""
        B, L, d = x.shape

        def heads(t):
            return t.view(B, L, self.num_heads, d // self.num_heads).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            heads(self.query(x)), heads(self.key(x)), heads(self.value(x)),
            attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0)
        return out.transpose(1, 2).reshape(B, L, d)


class SASRecBlock(nn.Module):
    """Single self-attention block with pre-norm residual pattern."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attention = SelfAttention(hidden_dim, num_heads, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = PointWiseFFN(hidden_dim, dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout1(self.attention(self.norm1(x), attn_mask))
        x = x + self.dropout2(self.ffn(self.norm2(x)))
        return x


def real_positions(item_seq: torch.Tensor) -> torch.Tensor:
    """[B, L] bool, True where item_seq holds an item (ID 0 is padding)."""
    return item_seq != 0


def attention_mask(item_seq: torch.Tensor) -> torch.Tensor:
    """
    [B, 1, L, L] bool, True where query i may attend to key j: j <= i and j is no padding.
    Each position also attends to itself, so no row is empty (an empty row can give NaN);
    padding outputs are zeroed afterwards.
    """
    L = item_seq.shape[1]
    causal = torch.ones(L, L, dtype=torch.bool, device=item_seq.device).tril()
    real_keys = real_positions(item_seq)[:, None, :]  # [B, 1, L]
    itself = torch.eye(L, dtype=torch.bool, device=item_seq.device)
    return ((causal & real_keys) | itself).unsqueeze(1)


class SASRec(nn.Module):
    """
    Self-Attentive Sequential Recommendation model.

    Input: left-padded sequences of 1-based item IDs (0 = padding).
    Output: per-position scores over all items via shared embedding dot product.
    """

    def __init__(
        self,
        num_items: int,
        hidden_dim: int,
        num_blocks: int,
        num_heads: int,
        max_seq_len: int,
        dropout: float,
    ):
        super().__init__()
        self.num_items = num_items
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len

        self.item_embedding = nn.Embedding(num_items + 1, hidden_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_dim)
        self.emb_dropout = nn.Dropout(dropout)

        # stacked self-attention blocks
        self.blocks = nn.ModuleList([
            SASRecBlock(hidden_dim, num_heads, dropout)
            for _ in range(num_blocks)
        ])

        # final LayerNorm after last block
        self.final_norm = nn.LayerNorm(hidden_dim)
        self._init_weights()

    def _init_weights(self):
        """TF's default, as the official code sets none: Glorot uniform weights, zero biases."""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.xavier_uniform_(module.weight)
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def embed(self, item_seq: torch.Tensor) -> torch.Tensor:
        """Item embedding * sqrt(d) + position embedding (unscaled, as in the official code)."""
        positions = torch.arange(item_seq.shape[1], device=item_seq.device)
        x = self.item_embedding(item_seq) * math.sqrt(self.hidden_dim) + self.position_embedding(positions)
        return self.emb_dropout(x) * real_positions(item_seq).unsqueeze(-1)

    def encode(self, item_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            item_seq: [B, max_len] 1-based item IDs (0 = padding)

        Returns:
            x: [B, max_len, hidden_dim] hidden states at each position
        """
        mask = attention_mask(item_seq)
        pad_mask = real_positions(item_seq).unsqueeze(-1)  # [B, L, 1]
        x = self.embed(item_seq)

        # apply self-attention blocks, re-zeroing padding after each
        for block in self.blocks:
            x = block(x, attn_mask=mask) * pad_mask

        return self.final_norm(x)

    def forward(self, item_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            item_seq: [B, max_len] 1-based item IDs (0 = padding)

        Returns:
            scores: [B, max_len, num_items+1] prediction scores at each position
        """
        return self.encode(item_seq) @ self.item_embedding.weight.T

    def compute_loss(
        self,
        item_seq: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
    ) -> torch.Tensor:
        """BCE loss per non-padding position."""
        x = self.encode(item_seq)  # [B, L, D]

        # direct dot product for pos/neg only — avoids full matrix multiplication
        pos_emb = self.item_embedding(pos_items)   # [B, L, D]
        neg_emb = self.item_embedding(neg_items)   # [B, L, D]
        pos_scores = (x * pos_emb).sum(-1)         # [B, L]
        neg_scores = (x * neg_emb).sum(-1)         # [B, L]

        # BCE loss
        pos_loss = F.binary_cross_entropy_with_logits(pos_scores, torch.ones_like(pos_scores), reduction='none')
        neg_loss = F.binary_cross_entropy_with_logits(neg_scores, torch.zeros_like(neg_scores), reduction='none')

        # derive padding mask from pos_items
        pad_mask = (pos_items != 0).float()
        loss = (pos_loss + neg_loss) * pad_mask

        # average over valid positions
        num_valid = pad_mask.sum()
        if num_valid > 0:
            return loss.sum() / num_valid
        return torch.tensor(0.0, requires_grad=True, device=item_seq.device)
