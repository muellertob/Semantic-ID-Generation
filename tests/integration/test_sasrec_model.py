"""
TDD tests for SASRec benchmark model.
"""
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
