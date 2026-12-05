"""CPU regression for checkpointed adapters behind frozen embeddings."""
import importlib.util
import unittest
from train_gate import CHECKPOINTING_KWARGS


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch is not installed")
class TrainingGradientTests(unittest.TestCase):
    def test_frozen_input_still_updates_adapter(self):
        import torch
        from torch.utils.checkpoint import checkpoint
        torch.manual_seed(42)
        embedding = torch.nn.Embedding(10, 4)
        embedding.requires_grad_(False)
        base = torch.nn.Linear(4, 4)
        base.requires_grad_(False)
        adapter_a = torch.nn.Linear(4, 2, bias=False)
        adapter_b = torch.nn.Linear(2, 4, bias=False)
        torch.nn.init.zeros_(adapter_b.weight)
        optimizer = torch.optim.SGD(list(adapter_a.parameters()) + list(adapter_b.parameters()), lr=0.1)
        inputs = embedding(torch.tensor([1, 2, 3]))
        self.assertFalse(inputs.requires_grad)
        def block(x):
            return base(x) + adapter_b(adapter_a(x))
        before = adapter_b.weight.detach().clone()
        loss = checkpoint(block, inputs, **CHECKPOINTING_KWARGS).square().mean()
        self.assertTrue(loss.requires_grad)
        loss.backward()
        self.assertIsNotNone(adapter_b.weight.grad)
        self.assertTrue(torch.isfinite(adapter_b.weight.grad).all())
        self.assertGreater(adapter_b.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(embedding.weight.grad)
        self.assertIsNone(base.weight.grad)
        optimizer.step()
        self.assertFalse(torch.equal(before, adapter_b.weight))


if __name__ == "__main__":
    unittest.main()
