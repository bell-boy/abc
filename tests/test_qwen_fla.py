"""Optional CUDA parity check for the Qwen training kernel."""

import importlib.util
import unittest

import torch

from abc_minimal.qwen.model import (
    DeltaNet, QwenConfig, RMSNorm, VisionAttention,
)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    and importlib.util.find_spec("fla") is not None,
    "requires a BF16 GPU and fla-core",
)
class FlashDeltaTest(unittest.TestCase):
    def check_parity(self, layer, shape, *args):
        layer.cuda()
        x = torch.randn(shape, device="cuda", requires_grad=True)
        dy = torch.randn_like(x)

        def evaluate(fused):
            layer.use_fla = fused
            with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                y = layer(x, *args)
            return (y, *torch.autograd.grad(y, (x, *layer.parameters()), dy))

        names = ["output", "input", *dict(layer.named_parameters())]
        for name, ref, actual in zip(names, evaluate(False), evaluate(True)):
            with self.subTest(layer=type(layer).__name__, tensor=name):
                err = (ref.float() - actual.float()).norm() / ref.float().norm()
                self.assertLess(err.item(), 0.03)

    def test_fused_delta_block(self):
        torch.manual_seed(123)
        self.check_parity(DeltaNet(QwenConfig()), (4, 192, 1024), None)

    def test_rotary_and_rms_norm(self):
        torch.manual_seed(45)
        angles = torch.randn(196, 32, device="cuda").repeat(1, 2)
        self.check_parity(VisionAttention(QwenConfig()), (3, 196, 768),
                          (angles.cos(), angles.sin()))
        self.check_parity(RMSNorm(1024), (4, 192, 1024))
