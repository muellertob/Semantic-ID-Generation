"""
TDD tests for SASRec benchmark model.
"""
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Embedding layer tests
# ---------------------------------------------------------------------------

class TestEmbeddingLayer:

    def test_output_shape(self):
        """Embedding output shape is [B, max_len, num_items+1]."""
        from modules.sasrec.model import SASRec

        model = SASRec(num_items=100, hidden_dim=32, num_blocks=1, num_heads=1, max_seq_len=10, dropout=0.0)
        item_seq = torch.tensor([[0, 0, 5, 12, 3], [0, 7, 8, 1, 20]])
        model.eval()
        with torch.no_grad():
            scores = model(item_seq)
        assert scores.shape == (2, 5, 101)

    def test_padding_gets_zero_embedding(self):
        """Padding index 0 produces a zero vector in the item embedding."""
        from modules.sasrec.model import SASRec

        model = SASRec(num_items=50, hidden_dim=16, num_blocks=1, num_heads=1, max_seq_len=5, dropout=0.0)
        assert torch.all(model.item_embedding.weight[0] == 0)
        assert model.item_embedding.weight.requires_grad is True

    def test_positional_embedding_added(self):
        """Same item at different positions produces different output representations."""
        from modules.sasrec.model import SASRec

        model = SASRec(num_items=50, hidden_dim=16, num_blocks=1, num_heads=1, max_seq_len=5, dropout=0.0)
        model.eval()
        seq1 = torch.tensor([[1, 0, 0, 0, 0]])
        seq2 = torch.tensor([[0, 0, 0, 0, 1]])
        with torch.no_grad():
            out1 = model(seq1)
            out2 = model(seq2)
        assert not torch.allclose(out1, out2)


# ---------------------------------------------------------------------------
# Causal mask tests
# ---------------------------------------------------------------------------

class TestCausalMask:

    def test_future_positions_masked(self):
        """Changing a future item must not affect the output at an earlier position."""
        from modules.sasrec.model import SASRec

        model = SASRec(num_items=20, hidden_dim=16, num_blocks=1, num_heads=1, max_seq_len=4, dropout=0.0)
        model.eval()

        seq = torch.tensor([[0, 0, 5, 10]])
        seq_modified = torch.tensor([[0, 0, 5, 15]])
        with torch.no_grad():
            out1 = model(seq)
            out2 = model(seq_modified)

        # position 2 (item 5) must be unaffected by the changed position 3
        assert torch.allclose(out1[0, 2], out2[0, 2], atol=1e-5)


# ---------------------------------------------------------------------------
# Self-attention block tests
# ---------------------------------------------------------------------------

class TestSelfAttentionBlock:

    def test_single_block_output_shape(self):
        """Single attention block preserves shape [B, n, num_items+1]."""
        from modules.sasrec.model import SASRec

        B, n, d = 4, 10, 32
        model = SASRec(num_items=50, hidden_dim=d, num_blocks=1, num_heads=1, max_seq_len=n, dropout=0.0)
        model.eval()
        seq = torch.randint(1, 51, (B, n))
        with torch.no_grad():
            scores = model(seq)
        assert scores.shape == (B, n, 51)

    def test_stacked_blocks_output_shape(self):
        """Multiple stacked blocks preserve shape [B, n, num_items+1]."""
        from modules.sasrec.model import SASRec

        B, n, d = 4, 10, 32
        model = SASRec(num_items=50, hidden_dim=d, num_blocks=3, num_heads=1, max_seq_len=n, dropout=0.0)
        model.eval()
        seq = torch.randint(1, 51, (B, n))
        with torch.no_grad():
            scores = model(seq)
        assert scores.shape == (B, n, 51)


# ---------------------------------------------------------------------------
# Prediction layer tests
# ---------------------------------------------------------------------------

class TestPredictionLayer:

    def test_prediction_scores_shape(self):
        """Full-rank prediction scores have shape [B, max_len, num_items+1]."""
        from modules.sasrec.model import SASRec

        num_items = 100
        model = SASRec(num_items=num_items, hidden_dim=32, num_blocks=2, num_heads=1, max_seq_len=10, dropout=0.0)
        model.eval()
        seq = torch.randint(0, num_items + 1, (3, 10))
        with torch.no_grad():
            scores = model(seq)
        assert scores.shape == (3, 10, num_items + 1)

    def test_shared_embedding_weights(self):
        """No separate output projection — prediction uses item_embedding.weight."""
        from modules.sasrec.model import SASRec

        model = SASRec(num_items=50, hidden_dim=16, num_blocks=1, num_heads=1, max_seq_len=5, dropout=0.0)
        assert not hasattr(model, "output_projection") or model.output_projection is None


# ---------------------------------------------------------------------------
# Loss computation tests
# ---------------------------------------------------------------------------

class TestLossComputation:

    def test_padding_ignored_in_loss(self):
        """Loss is zero when the entire sequence is padding."""
        from modules.sasrec.model import SASRec

        model = SASRec(num_items=50, hidden_dim=16, num_blocks=1, num_heads=1, max_seq_len=5, dropout=0.0)
        model.eval()

        # Input and target are all padding (0)
        item_seq = torch.zeros(2, 5, dtype=torch.long)
        pos_items = torch.zeros(2, 5, dtype=torch.long)
        neg_items = torch.full((2, 5), 2, dtype=torch.long)

        with torch.no_grad():
            loss = model.compute_loss(item_seq, pos_items, neg_items)

        assert loss.item() == 0.0


# ---------------------------------------------------------------------------
# Built like the original: sqrt(d), Glorot init, attention of Eq. 3 with the padding key mask
# ---------------------------------------------------------------------------

def _small_model(num_blocks=1, num_items=6, max_seq_len=3):
    from modules.sasrec.model import SASRec
    return SASRec(num_items=num_items, hidden_dim=4, num_blocks=num_blocks, num_heads=1,
                  max_seq_len=max_seq_len, dropout=0.0)


class TestBuiltLikeTheOriginal:

    def test_item_embedding_is_scaled_by_sqrt_d_the_position_embedding_not(self):
        # d 4, sqrt(d) 2; input [[0, 1]]: padding -> 0; item 1 -> 2 * [1, 2, 3, 4] + 0.5
        model = _small_model(max_seq_len=2).eval()
        with torch.no_grad():
            model.item_embedding.weight[1] = torch.tensor([1.0, 2.0, 3.0, 4.0])
            model.position_embedding.weight[:] = 0.5
            embedded = model.embed(torch.tensor([[0, 1]]))
        assert embedded.tolist() == [[[0.0, 0.0, 0.0, 0.0], [2.5, 4.5, 6.5, 8.5]]]

    def test_scores_use_the_unscaled_item_table(self):
        # sqrt(d) scales only the input, not the scoring table
        model = _small_model().eval()
        item_seq = torch.tensor([[0, 2, 5]])
        with torch.no_grad():
            assert torch.equal(model(item_seq), model.encode(item_seq) @ model.item_embedding.weight.T)

    def test_every_weight_matrix_gets_glorot_uniform(self):
        # every weight matrix, with Q, K, V as three separate d x d matrices
        with patch("torch.nn.init.xavier_uniform_", wraps=torch.nn.init.xavier_uniform_) as glorot:
            model = _small_model(num_blocks=2)
        names = {id(param): name for name, param in model.named_parameters()}
        initialised = sorted(names[id(call.args[0])] for call in glorot.call_args_list)
        expected = sorted(["item_embedding.weight", "position_embedding.weight"] + [
            f"blocks.{b}.{layer}.weight" for b in (0, 1)
            for layer in ("attention.query", "attention.key", "attention.value", "ffn.w1", "ffn.w2")])
        assert initialised == expected

    def test_biases_start_at_zero_layer_norm_at_one_and_the_padding_row_at_zero(self):
        # distinct values of every 1-D parameter of a one-block model (TF defaults); the padding
        # row is reset to 0 after Glorot
        model = _small_model()
        vectors = {name: param.unique().tolist() for name, param in model.named_parameters()
                   if param.dim() == 1}
        assert vectors == {
            **{f"blocks.0.{layer}.bias": [0.0] for layer in (
                "norm1", "attention.query", "attention.key", "attention.value", "norm2", "ffn.w1", "ffn.w2")},
            "blocks.0.norm1.weight": [1.0], "blocks.0.norm2.weight": [1.0],
            "final_norm.weight": [1.0], "final_norm.bias": [0.0],
        }
        assert model.item_embedding.weight[0].tolist() == [0.0, 0.0, 0.0, 0.0]

    def test_queries_attend_to_earlier_real_keys_and_always_to_themselves(self):
        # input [[0, 0, 3, 5]]; rows = queries, columns = keys
        from modules.sasrec.model import attention_mask

        assert attention_mask(torch.tensor([[0, 0, 3, 5]])).tolist() == [[[
            [True, False, False, False],
            [False, True, False, False],
            [False, False, True, False],
            [False, False, True, True],
        ]]]

    def test_padding_positions_have_zero_states_and_no_nan(self):
        # input [[0, 0, 3]]; the final LayerNorm maps a zero state to its bias, 0
        model = _small_model(max_seq_len=3).eval()
        with torch.no_grad():
            states = model.encode(torch.tensor([[0, 0, 3]]))
        assert states[0, :2].tolist() == [[0.0] * 4, [0.0] * 4]
        assert bool(torch.isfinite(states[0, 2]).all())

    def test_a_block_has_no_output_projection(self):
        # paper Eq. 3: only W^Q, W^K, W^V
        from modules.sasrec.model import SASRecBlock

        names = sorted(name for name, _ in SASRecBlock(4, 1, 0.0).named_parameters())
        assert names == sorted(f"{layer}.{kind}" for kind in ("weight", "bias") for layer in (
            "norm1", "attention.query", "attention.key", "attention.value", "norm2", "ffn.w1", "ffn.w2"))


# ---------------------------------------------------------------------------
# Negative sampling tests
# ---------------------------------------------------------------------------

class TestNegativeSampling:
    # S^u is given 1-based, as the sampler gets it; 0 in pos_items marks a position without loss

    def test_negatives_avoid_the_users_training_items(self):
        # 6 items, S^u {1, 2, 3, 4} holding the positive 4: only 5 and 6 are left
        # (200 draws miss one of them with probability 2 * 0.5**200)
        from modules.sasrec.model import sample_negatives

        torch.manual_seed(0)
        pos_items = torch.full((200, 1), 4)
        neg_items = sample_negatives(pos_items, 6, [{1, 2, 3, 4}] * 200)
        assert set(neg_items.flatten().tolist()) == {5, 6}

    def test_a_positive_outside_the_training_items_is_excluded_too(self):
        # a validation target 5 lies outside S^u {1, 2, 3, 4}: only 6 is left
        from modules.sasrec.model import sample_negatives

        torch.manual_seed(0)
        pos_items = torch.full((200, 1), 5)
        neg_items = sample_negatives(pos_items, 6, [{1, 2, 3, 4}] * 200)
        assert set(neg_items.flatten().tolist()) == {6}

    def test_only_target_positions_get_a_negative(self):
        # 4 items, S^u {1, 2, 3} with the positive 3 at the last position: its negative is 4,
        # the padded positions keep 0
        from modules.sasrec.model import sample_negatives

        neg_items = sample_negatives(torch.tensor([[0, 0, 3]]), 4, [{1, 2, 3}])
        assert neg_items.tolist() == [[0, 0, 4]]

    def test_no_valid_negative_fails_loudly(self):
        # 4 items: S^u {1, 2, 3} and the positive 4 leave nothing to draw
        from modules.sasrec.model import sample_negatives

        with pytest.raises(ValueError, match="no negative for row 0"):
            sample_negatives(torch.tensor([[0, 4]]), 4, [{1, 2, 3}])


# ---------------------------------------------------------------------------
# Training step test
# ---------------------------------------------------------------------------

class TestTrainStep:

    def test_single_train_step(self):
        """A single forward+backward pass produces a finite, positive loss."""
        from modules.sasrec.model import SASRec, sample_negatives

        num_items = 50
        model = SASRec(num_items=num_items, hidden_dim=16, num_blocks=1, num_heads=1, max_seq_len=5, dropout=0.0)
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        item_seq = torch.tensor([[0, 0, 3, 5, 10], [0, 1, 2, 8, 15]])
        pos_items = torch.tensor([[0, 3, 5, 10, 20], [1, 2, 8, 15, 30]])
        neg_items = sample_negatives(pos_items, num_items, [set(), set()])

        optimizer.zero_grad()
        loss = model.compute_loss(item_seq, pos_items, neg_items)
        loss.backward()
        optimizer.step()

        assert loss.item() > 0
        assert torch.isfinite(torch.tensor(loss.item()))


# ---------------------------------------------------------------------------
# Loss at the last position (training batches of sasrec_train_collate_fn)
# ---------------------------------------------------------------------------

def test_loss_counts_only_the_last_position():
    # the batch layout of sasrec_train_collate_fn: target at the last position, 0 elsewhere;
    # the negatives at the other positions must not count either
    from modules.sasrec.model import SASRec

    torch.manual_seed(0)
    model = SASRec(num_items=10, hidden_dim=8, num_blocks=1, num_heads=1, max_seq_len=4, dropout=0.0)
    model.eval()
    item_seq = torch.tensor([[0, 0, 1, 2], [0, 3, 4, 5]])
    pos = torch.tensor([[0, 0, 0, 6], [0, 0, 0, 7]])
    neg = torch.tensor([[8, 8, 8, 8], [9, 9, 9, 9]])

    loss = model.compute_loss(item_seq, pos, neg)

    last = model(item_seq)[:, -1]  # [B, num_items + 1]
    rows = torch.arange(2)
    expected = (F.softplus(-last[rows, pos[:, -1]]) + F.softplus(last[rows, neg[:, -1]])).mean()
    torch.testing.assert_close(loss, expected)
