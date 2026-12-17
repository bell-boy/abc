"""Fixed-resolution Qwen VLA using the official tokenizer and local weights."""

import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn

from .model import QwenConfig, QwenModel


def positions_for_images(side, cameras, length):
    """Each image takes side**2 tokens but advances text positions by side."""
    positions = []
    offset = 0
    for _ in range(cameras):
        positions.append((offset,) * 3)
        offset += 1
        positions.extend(
            (offset, offset + y, offset + x) for y in range(side) for x in range(side)
        )
        offset += side
        positions.append((offset,) * 3)
        offset += 1
    positions.extend((offset + i,) * 3 for i in range(length - len(positions)))
    return torch.tensor(positions)


class QwenVLABackbone(nn.Module):
    def __init__(
        self, config, *, state_dim, model_config=None, parameter_dtype=torch.float32
    ):
        super().__init__()
        self.config = config
        self.model_config = model_config or QwenConfig(use_fla=os.getenv("ABC_QWEN_FLA") == "1")
        self.qwen_model = QwenModel(self.model_config).to(parameter_dtype)
        if config.load_base_checkpoint:
            if not config.checkpoint:
                raise ValueError("Qwen base checkpoint file is required")
            weights = load_file(str(Path(config.checkpoint).expanduser()))
            # Multi-token prediction is only used for generation.
            self.qwen_model.load_state_dict(
                {
                    k.removeprefix("model."): v
                    for k, v in weights.items()
                    if not k.startswith("mtp.")
                },
                strict=True,
            )
        self.tokenizer = Tokenizer.from_file(
            str(Path(__file__).with_name("tokenizer.json"))
        )
        self.end_token = self.tokenizer.token_to_id("<|endoftext|>")
        self.image_boundaries = [
            self.tokenizer.token_to_id("<|vision_start|>"),
            self.tokenizer.token_to_id("<|vision_end|>"),
        ]
        self.state_proj_mlp = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.SiLU(),
            nn.Linear(256, self.model_config.hidden_size),
        ).to(parameter_dtype)
        self.state_proj_mlp.requires_grad_(config.proprio_token)
        self.qwen_model.requires_grad_(config.train_backbone)
        self.vision_tower.requires_grad_(
            config.train_backbone and config.train_vision
        )
        self.qwen_model.language_model.embed_tokens.requires_grad_(
            config.train_backbone and config.train_token_embedding
        )

    @property
    def encoder(self):
        return self.qwen_model

    @property
    def vision_tower(self):
        return self.encoder.visual

    @property
    def decoder(self):
        return self.encoder.language_model

    @property
    def decoder_layers(self):
        return self.decoder.layers

    @property
    def vision_blocks(self):
        return self.vision_tower.blocks

    def set_feature_layer(self, index):
        self.depth = index + 1
        self.decoder_layers[self.depth :].requires_grad_(False)
        self.encoder.language_model.norm.requires_grad_(False)

    def forward(self, batch):
        images = batch["images"]
        b, cameras = images.shape[:2]
        size = self.config.image_size
        side = size // 32
        length = self.config.fixed_seq_len
        prefix = cameras * (side**2 + 2) + int(self.config.proprio_token)
        # Use Qwen's end-of-text boundary as the final action cue.
        prompts = [
            self.tokenizer.encode(p.replace("_", " ")).ids + [self.end_token]
            for p in batch["prompt"]
        ]
        needed = prefix + max(map(len, prompts))
        if needed > length:
            raise ValueError(
                f"multimodal sequence needs {needed} tokens but fixed_seq_len={length}"
            )
        device = images.device
        ids = torch.tensor(
            [
                self.image_boundaries
                + p
                + [self.end_token] * (length - prefix - len(p))
                for p in prompts
            ],
            device=device,
        )
        text = self.encoder.language_model.embed_tokens(ids)
        pixels = images.flatten(0, 1).float()
        if pixels.shape[-2:] != (size, size):
            pixels = F.interpolate(
                pixels, size=(size, size), mode="bilinear", align_corners=False
            )
        checkpointing = self.config.activation_checkpointing
        features = self.encoder.visual((pixels * 2 - 1).to(text.dtype), checkpointing)
        features = features.view(b, cameras, side**2, -1)
        boundaries = text[:, :2].unsqueeze(1).expand(-1, cameras, -1, -1)
        visual = torch.cat((boundaries[:, :, :1], features, boundaries[:, :, 1:]), 2)
        parts = [visual.flatten(1, 2)]
        if self.config.proprio_token:
            parts.append(
                self.state_proj_mlp(batch["state"].to(text.dtype)).unsqueeze(1)
            )
        parts.append(text[:, 2:])
        positions = positions_for_images(side, cameras, length).to(device)
        hidden = self.encoder.language_model(
            torch.cat(parts, 1), positions, self.depth, checkpointing
        )
        lengths = torch.tensor([prefix + len(p) for p in prompts], device=device)
        # Causal layers cannot read right padding. Only pooling needs a mask.
        return hidden, torch.arange(length, device=device)[None, :] >= lengths[:, None]
