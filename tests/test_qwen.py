"""CPU parity test. Run with Transformers 5.5.4 installed for reference only."""

import tempfile
import unittest
from dataclasses import asdict
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from abc_minimal.config import VLAModelConfig, validate_vla_checkpoint_config
from abc_minimal.qwen.model import QwenConfig
from abc_minimal.vla import VLAPolicy, inference_model_config


class QwenTest(unittest.TestCase):
    def test_parity(self):
        from transformers import Qwen3_5Config, Qwen3_5Model

        torch.manual_seed(42)
        c = QwenConfig(
            hidden_size=32,
            intermediate_size=64,
            depth=4,
            heads=2,
            kv_heads=1,
            head_dim=64,
            linear_heads=2,
            linear_dim=16,
            vision_width=32,
            vision_heads=2,
            vision_depth=1,
            vision_intermediate=64,
            position_side=8,
        )
        ref = Qwen3_5Model(
            Qwen3_5Config(
                text_config={
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 64,
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 2,
                    "linear_key_head_dim": 16,
                    "linear_value_head_dim": 16,
                    "vocab_size": c.vocab_size,
                    "rope_parameters": {
                        "rope_type": "default",
                        "rope_theta": 1e7,
                        "partial_rotary_factor": 0.25,
                        "mrope_section": [3, 3, 2],
                    },
                },
                vision_config={
                    "depth": 1,
                    "hidden_size": 32,
                    "num_heads": 2,
                    "intermediate_size": 64,
                    "out_hidden_size": 32,
                    "num_position_embeddings": 64,
                    "patch_size": 16,
                },
                image_token_id=248056,
            )
        ).eval()
        config = VLAModelConfig(camera_keys=("top", "left"))
        config.backbone.name = "qwen3.5-0.8b"
        config.backbone.image_size = 192
        config.backbone.fixed_seq_len = 96
        config.backbone.proprio_token = False
        config.dit.hidden_size = 32
        config.dit.depth = 1
        with (
            tempfile.NamedTemporaryFile(suffix=".safetensors") as f,
            patch("abc_minimal.qwen.backbone.QwenConfig", return_value=c),
        ):
            weights = {"model." + k: v for k, v in ref.state_dict().items()}
            weights["mtp.unused"] = torch.ones(1)
            save_file(weights, f.name)
            config.backbone.checkpoint = f.name
            policy = VLAPolicy(config, backbone_autocast=False).eval()
        batch = {
            "images": torch.rand(2, 2, 3, 192, 192),
            "prompt": ["pick_up", "open_the_left_door"],
            "state": torch.randn(2, 14),
        }
        # Pack the reference patches in Qwen processor order.
        pixels = (batch["images"] * 2 - 1).reshape(4, 3, 6, 2, 16, 6, 2, 16)
        pixels = (
            pixels.permute(0, 2, 5, 3, 6, 1, 4, 7)
            .reshape(-1, 3, 1, 16, 16)
            .expand(-1, -1, 2, -1, -1)
        )
        tokens = []
        for prompt in batch["prompt"]:
            ids = ([248053] + [248056] * 36 + [248054]) * 2
            ids += policy.vla.tokenizer.encode(prompt.replace("_", " ")).ids + [248044]
            tokens.append(ids)
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(t) for t in tokens], batch_first=True, padding_value=248044
        )
        with torch.no_grad():
            expected = ref(
                input_ids=ids,
                pixel_values=pixels.reshape(-1, 1536),
                image_grid_thw=torch.tensor([[1, 12, 12]] * 4),
                mm_token_type_ids=(ids == 248056).int(),
                use_cache=False,
            ).last_hidden_state
            actual, mask = policy.vla(batch)
            for i, t in enumerate(tokens):
                self.assertEqual((~mask[i]).sum().item(), len(t))
                torch.testing.assert_close(
                    policy.vla.encoder.language_model.norm(actual[i, ~mask[i]]),
                    expected[i, : len(t)],
                    atol=2e-5,
                    rtol=2e-5,
                )
        config = inference_model_config(config)
        config.backbone.proprio_token = True
        config.backbone.activation_checkpointing = True
        with patch("abc_minimal.qwen.backbone.QwenConfig", return_value=c):
            restored = VLAPolicy(config, backbone_autocast=True)
        restored.load_state_dict(policy.state_dict())
        batch["actions"] = torch.randn(2, 30, 14)
        loss = restored(batch)
        self.assertTrue(torch.isfinite(loss))
        # AdaLN-Zero initially blocks gradients from the head to the encoder.
        (loss + restored.encode_condition(batch)[:, 0].sum()).backward()
        for p in [
            restored.vla.state_proj_mlp[0].weight,
            restored.vla.encoder.visual.patch_embed.proj.weight,
        ]:
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
        restored.eval()
        restored.vla.to(torch.bfloat16)
        restored.backbone_autocast = False
        actions = restored.sample_actions(batch, num_steps=1)
        self.assertEqual(actions.shape, (2, 30, 14))
        self.assertTrue(torch.isfinite(actions).all())

    def test_metadata(self):
        config = VLAModelConfig()
        old = asdict(config)
        del old["backbone"]["name"]
        self.assertTrue(validate_vla_checkpoint_config(config, {"model_config": old}))
        config.backbone.name = "qwen3.5-0.8b"
        with self.assertRaisesRegex(ValueError, "backbone.name"):
            validate_vla_checkpoint_config(config, {"model_config": old})
        saved = asdict(config)
        saved["backbone"]["feature_layer"] = 23
        self.assertTrue(validate_vla_checkpoint_config(config, {"model_config": saved}))


if __name__ == "__main__":
    unittest.main()
