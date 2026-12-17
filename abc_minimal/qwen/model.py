"""Qwen3.5-0.8B image and text encoders for fixed-size VLA observations.

Parameter paths follow Qwen/Qwen3.5-0.8B. Only full-sequence, right-padded
encoding is needed, so no generation cache, video support or LM head.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class QwenConfig:
    hidden_size: int = 1024
    vocab_size: int = 248320
    intermediate_size: int = 3584
    depth: int = 24
    heads: int = 8
    kv_heads: int = 2
    head_dim: int = 256
    linear_heads: int = 16
    linear_dim: int = 128
    vision_width: int = 768
    vision_heads: int = 12
    vision_depth: int = 12
    vision_intermediate: int = 3072
    position_side: int = 48
    use_fla: bool = False


def run_blocks(blocks, x, angles, checkpointing):
    rope = (angles.cos(), angles.sin())
    for block in blocks:
        if checkpointing and block.training and torch.is_grad_enabled():
            x = checkpoint(block, x, rope, use_reentrant=False)
        else:
            x = block(x, rope)
    return x


def rotate(x, rope):
    cos, sin = rope
    part = x[..., : cos.size(-1)].float()
    left, right = part.chunk(2, -1)
    rotated = part * cos + torch.cat((-right, left), -1) * sin
    return torch.cat((rotated.to(x.dtype), x[..., cos.size(-1) :]), -1)


class VisionAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.vision_heads
        self.use_fla = c.use_fla
        self.qkv = nn.Linear(c.vision_width, 3 * c.vision_width)
        self.proj = nn.Linear(c.vision_width, c.vision_width)

    def forward(self, x, rope):
        q, k, v = (
            self.qkv(x).view(*x.shape[:2], 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        )
        if self.use_fla and q.is_cuda and q.dtype == torch.bfloat16 and q.size(-1) == 64:
            from fla.modules.rotary.ops import rotary_embedding

            # Vision uses full-head RoPE with duplicate angle halves. FLA
            # expects one half of the cache and a time-major head layout.
            half = q.size(-1) // 2
            cos, sin = (p[:, :half].to(q.dtype).contiguous() for p in rope)
            q = rotary_embedding(q.transpose(1, 2).contiguous(), cos, sin).transpose(1, 2)
            k = rotary_embedding(k.transpose(1, 2).contiguous(), cos, sin).transpose(1, 2)
        else:
            q, k = rotate(q, rope), rotate(k, rope)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape_as(x))


class VisionBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        w = c.vision_width
        self.norm1 = nn.LayerNorm(w, eps=1e-6)
        self.norm2 = nn.LayerNorm(w, eps=1e-6)
        self.attn = VisionAttention(c)
        self.mlp = nn.Module()
        self.mlp.linear_fc1 = nn.Linear(w, c.vision_intermediate)
        self.mlp.linear_fc2 = nn.Linear(c.vision_intermediate, w)

    def forward(self, x, rope):
        x = x + self.attn(self.norm1(x), rope)
        return x + self.mlp.linear_fc2(
            F.gelu(self.mlp.linear_fc1(self.norm2(x)), approximate="tanh")
        )


class Vision(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        w = c.vision_width
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv3d(3, w, (2, 16, 16), stride=(2, 16, 16))
        self.pos_embed = nn.Embedding(c.position_side**2, w)
        self.blocks = nn.ModuleList(VisionBlock(c) for _ in range(c.vision_depth))
        self.merger = nn.Module()
        self.merger.norm = nn.LayerNorm(w, eps=1e-6)
        self.merger.linear_fc1 = nn.Linear(4 * w, 4 * w)
        self.merger.linear_fc2 = nn.Linear(4 * w, c.hidden_size)

    def forward(self, images, checkpointing=False):
        # A still image fills both frames of the temporal patch.
        x = self.patch_embed.proj(
            images.unsqueeze(2).expand(-1, -1, 2, -1, -1)
        ).squeeze(2)
        b, w, h, _ = x.shape
        pos = self.pos_embed.weight.T.reshape(
            1, w, self.c.position_side, self.c.position_side
        )
        x = x + F.interpolate(
            pos.float(), size=(h, h), mode="bilinear", align_corners=True
        ).to(x.dtype)
        # Group neighboring 2x2 patches before attention and the spatial merger.
        order = (
            torch.arange(h * h, device=x.device)
            .view(h // 2, 2, h // 2, 2)
            .transpose(1, 2)
            .flatten()
        )
        x = x.flatten(2).transpose(1, 2)[:, order]
        coords = torch.stack((order // h, order % h), -1)
        n = w // self.c.vision_heads // 4
        freq = 10000.0 ** (-torch.arange(n, device=x.device).float() / n)
        angles = (coords[..., None] * freq).flatten(1).repeat(1, 2)
        x = run_blocks(self.blocks, x, angles, checkpointing)
        m = self.merger
        return m.linear_fc2(F.gelu(m.linear_fc1(m.norm(x).reshape(b, -1, 4 * w))))


class RMSNorm(nn.Module):
    def __init__(self, width, use_fla=False):
        super().__init__()
        self.use_fla = use_fla
        self.weight = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        if self.use_fla and x.is_cuda and (x.dtype == torch.bfloat16 or torch.is_autocast_enabled("cuda")):
            from fla.modules.norm.layernorm import rms_norm

            return rms_norm(x, 1 + self.weight.float(), None, eps=1e-6)
        return (
            F.rms_norm(x.float(), (x.size(-1),), eps=1e-6) * (1 + self.weight.float())
        ).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.d = c.head_dim
        self.q_proj = nn.Linear(c.hidden_size, 2 * c.heads * self.d, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, c.kv_heads * self.d, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, c.kv_heads * self.d, bias=False)
        self.o_proj = nn.Linear(c.heads * self.d, c.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.d, c.use_fla)
        self.k_norm = RMSNorm(self.d, c.use_fla)

    def forward(self, x, rope):
        shape = (*x.shape[:2], -1, self.d)
        q, gate = self.q_proj(x).view(*x.shape[:2], -1, 2 * self.d).chunk(2, -1)
        k = self.k_norm(self.k_proj(x).view(shape))
        v = self.v_proj(x).view(shape)
        y = F.scaled_dot_product_attention(
            rotate(self.q_norm(q).transpose(1, 2), rope),
            rotate(k.transpose(1, 2), rope),
            v.transpose(1, 2),
            is_causal=True,
            enable_gqa=True,
        )
        return self.o_proj((y.transpose(1, 2) * gate.sigmoid()).flatten(2))


def delta_rule(q, k, v, g, beta):
    """Solve the causal delta updates in parallel within each 64-token chunk."""
    with torch.autocast(device_type=q.device.type, enabled=False):
        q, k, v = [t.transpose(1, 2).float() for t in (q, k, v)]
        q, k = [
            t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6) for t in (q, k)
        ]
        q = q * q.size(-1) ** -0.5
        state = q.new_zeros(*q.shape[:2], q.size(-1), v.size(-1))
        outputs = []
        tensors = (
            q,
            k,
            v,
            g.transpose(1, 2).unsqueeze(-1),
            beta.transpose(1, 2).float().unsqueeze(-1),
        )
        for query, key, value, decay, rate in zip(
            *(t.split(64, dim=2) for t in tensors)
        ):
            log = decay.cumsum(2)
            weights = (log - log.mT).tril().exp().tril()
            # Earlier writes to memory reduce the residual written by each key.
            lower = ((key @ key.mT) * weights * rate).tril(-1)
            rhs = rate * (value - log.exp() * (key @ state))
            updates = torch.linalg.solve_triangular(
                lower, rhs, upper=False, unitriangular=True
            )
            outputs.append(
                log.exp() * (query @ state) + ((query @ key.mT) * weights) @ updates
            )
            last = log[:, :, -1:]
            state = last.exp() * state + (key * (last - log).exp()).mT @ updates
        return torch.cat(outputs, 2).transpose(1, 2)


def fla_delta_rule(q, k, v, g, beta):
    """Run the same causal recurrence with FLA's chunked CUDA kernels."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    out, _ = chunk_gated_delta_rule(
        q, k, v, g, beta, use_qk_l2norm_in_kernel=True
    )
    return out


class DeltaNet(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.use_fla = c.use_fla
        self.d = c.linear_dim
        h = c.linear_heads
        w = h * self.d
        self.in_proj_qkv = nn.Linear(c.hidden_size, 3 * w, bias=False)
        self.in_proj_z = nn.Linear(c.hidden_size, w, bias=False)
        self.in_proj_a = nn.Linear(c.hidden_size, h, bias=False)
        self.in_proj_b = nn.Linear(c.hidden_size, h, bias=False)
        self.conv1d = nn.Conv1d(3 * w, 3 * w, 4, padding=3, groups=3 * w, bias=False)
        self.A_log = nn.Parameter(torch.zeros(h))
        self.dt_bias = nn.Parameter(torch.ones(h))
        self.norm = nn.RMSNorm(self.d, eps=1e-6)
        self.out_proj = nn.Linear(w, c.hidden_size, bias=False)

    def forward(self, x, rope):
        packed = self.in_proj_qkv(x)
        use_fla = self.use_fla and packed.is_cuda and packed.dtype in (torch.bfloat16, torch.float16)
        if use_fla:
            from fla.modules.causal_conv1d import causal_conv1d
            from fla.modules.norm.fused_norm_gate import rms_norm_gated

            # The Triton kernel consumes [batch, time, channels] directly.
            weight = self.conv1d.weight.squeeze(1).to(packed.dtype)
            y, _ = causal_conv1d(packed, weight, activation="silu")
        else:
            y = self.conv1d(packed.transpose(1, 2))[:, :, : x.size(1)]
            y = F.silu(y.transpose(1, 2))
        q, k, v = y.reshape(*x.shape[:2], 3, -1, self.d).unbind(2)
        g = -self.A_log.float().exp() * F.softplus(
            self.in_proj_a(x).float() + self.dt_bias
        )
        beta = self.in_proj_b(x).sigmoid()
        if use_fla:
            out = fla_delta_rule(q, k, v, g, beta)
            gate = self.in_proj_z(x).reshape_as(out)
            gated = rms_norm_gated(out, gate, self.norm.weight, None, eps=1e-6)
            return self.out_proj(gated.flatten(2))
        out = delta_rule(q, k, v, g, beta)
        normalized = F.rms_norm(out, (self.d,), self.norm.weight.float(), eps=1e-6)
        gated = normalized.flatten(2) * F.silu(self.in_proj_z(x).float())
        return self.out_proj(gated.to(v.dtype))


class DecoderBlock(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        w, d = c.hidden_size, c.intermediate_size
        self.input_layernorm = RMSNorm(w, c.use_fla)
        self.post_attention_layernorm = RMSNorm(w, c.use_fla)
        if index % 4 == 3:
            self.self_attn = Attention(c)
        else:
            self.linear_attn = DeltaNet(c)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(w, d, bias=False)
        self.mlp.up_proj = nn.Linear(w, d, bias=False)
        self.mlp.down_proj = nn.Linear(d, w, bias=False)

    def forward(self, x, rope):
        attn = self.self_attn if hasattr(self, "self_attn") else self.linear_attn
        x = x + attn(self.input_layernorm(x), rope)
        y = self.post_attention_layernorm(x)
        return x + self.mlp.down_proj(
            F.silu(self.mlp.gate_proj(y)) * self.mlp.up_proj(y)
        )


class Text(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(DecoderBlock(c, i) for i in range(c.depth))
        self.norm = RMSNorm(c.hidden_size)
        self.n = c.head_dim // 8

    def forward(self, x, positions, depth, checkpointing=False):
        # Interleave temporal, height and width coordinates for partial M-RoPE.
        i = torch.arange(self.n, device=x.device)
        freq = 1e7 ** (-i.float() / self.n)
        angles = (positions[:, i % 3] * freq).repeat(1, 2)
        return run_blocks(self.layers[:depth], x, angles, checkpointing)


class QwenModel(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.visual = Vision(c)
        self.language_model = Text(c)
