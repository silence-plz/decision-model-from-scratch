import unittest

try:
    import torch
    from torch import nn
    from chun.model import DecisionTransformer
    from chun.model import Chun
    from chun.training.objectives import decision_loss, ranked_probability_score
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ModelObjectiveTests(unittest.TestCase):
    def test_masked_probability_and_type_embedding_gradient(self):
        class FakeBackbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = type("Config", (), {"hidden_size": 4})()
                self.embeddings = nn.Embedding(32, 4)
                self.positions = nn.Embedding(16, 4)

            def forward(self, input_ids, attention_mask):
                indices = torch.arange(input_ids.shape[1], device=input_ids.device)
                hidden = self.embeddings(input_ids) + self.positions(indices)[None, :, :]
                return type("Output", (), {"last_hidden_state": hidden})()

        model = Chun("fake", freeze_backbone=True, num_heads=2,
                     dropout=0.0, backbone=FakeBackbone())
        ids = torch.tensor([[2, 1, 5, 1, 6], [2, 1, 7, 0, 0]])
        attention = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
        positions = torch.tensor([[1, 3], [1, 0]])
        mask = torch.tensor([[True, True], [True, False]])
        types = torch.tensor([0, 2])
        logits = model(ids, attention, positions, mask, types)
        self.assertEqual(tuple(logits.shape), (2, 2))
        self.assertEqual(logits.softmax(-1)[1, 1].item(), 0.0)
        loss = decision_loss(logits, torch.tensor([0, 0]), mask, types)
        loss.backward()
        self.assertIsNotNone(model.question_type_embedding.weight.grad)
        self.assertGreater(model.question_type_embedding.weight.grad.norm().item(), 0)
        self.assertIsNotNone(model.decision_transformer.layers[0].attention.qkv.weight.grad)
        self.assertEqual(model.backbone.embeddings.weight.grad, None)

    def test_decision_layers_ignore_padding_and_preserve_permutations(self):
        torch.manual_seed(11)
        model = DecisionTransformer(8, num_heads=2, num_layers=2, dropout=0.0).eval()
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 1744)
        x = torch.randn(1, 3, 8)
        mask = torch.ones(1, 3, dtype=torch.bool)
        permutation = torch.tensor([2, 0, 1])
        with torch.no_grad():
            base = model(x, mask)
            permuted = model(x[:, permutation], mask[:, permutation])
            padded = model(torch.cat([x, torch.randn(1, 4, 8)], 1),
                           torch.tensor([[True, True, True, False, False, False, False]]))
        self.assertTrue(torch.allclose(base[:, permutation], permuted, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(base, padded[:, :3], atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.equal(padded[:, 3:], torch.zeros_like(padded[:, 3:])))

    def test_normalized_rps_uses_only_real_thresholds(self):
        probabilities = torch.tensor([[0.0, 0.0, 1.0], [0.5, 0.5, 0.0]])
        labels = torch.tensor([2, 1])
        mask = torch.tensor([[True, True, True], [True, True, False]])
        score = ranked_probability_score(probabilities, labels, mask)
        self.assertAlmostEqual(score.item(), 0.125)


if __name__ == "__main__":
    unittest.main()
