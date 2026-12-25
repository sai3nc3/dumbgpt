"""Lightweight pre-norm causal Transformer language model (Mini-GPT).

Designed for clarity and educational readability using standard PyTorch layers:
- Token and learned positional embeddings
- RMSNorm pre-normalization
- Explicit multi-head causal self-attention with separate Q/K/V/O projections
- GELU feed-forward network
- Weight-tied language modeling head
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from minigpt.autocorrect import LightweightAutocorrector, get_default_autocorrector


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass
class GPTConfig:
    """Hyperparameters defining a MiniGPT model architecture."""

    vocab_size: int = 68
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.05
    bias: bool = False

    def validate(self) -> None:
        """Validate architectural hyperparameters and raise ValueError if invalid."""
        if not _is_plain_int(self.vocab_size) or self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be a positive int, got {self.vocab_size!r}")
        if not _is_plain_int(self.block_size) or self.block_size <= 0:
            raise ValueError(f"block_size must be a positive int, got {self.block_size!r}")
        if not _is_plain_int(self.n_layer) or self.n_layer <= 0:
            raise ValueError(f"n_layer must be a positive int, got {self.n_layer!r}")
        if not _is_plain_int(self.n_head) or self.n_head <= 0:
            raise ValueError(f"n_head must be a positive int, got {self.n_head!r}")
        if not _is_plain_int(self.n_embd) or self.n_embd <= 0:
            raise ValueError(f"n_embd must be a positive int, got {self.n_embd!r}")
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not math.isfinite(float(self.dropout))
            or not (0.0 <= float(self.dropout) < 1.0)
        ):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout!r}")
        if not isinstance(self.bias, bool):
            raise ValueError(f"bias must be a bool, got {self.bias!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-safe dictionary."""
        self.validate()
        return {
            "vocab_size": int(self.vocab_size),
            "block_size": int(self.block_size),
            "n_layer": int(self.n_layer),
            "n_head": int(self.n_head),
            "n_embd": int(self.n_embd),
            "dropout": float(self.dropout),
            "bias": bool(self.bias),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GPTConfig:
        """Reconstruct and validate a GPTConfig from a dictionary."""
        if not isinstance(data, dict):
            raise TypeError("Config payload must be a dictionary.")
        cfg = cls(
            vocab_size=data.get("vocab_size", 68),
            block_size=data.get("block_size", 128),
            n_layer=data.get("n_layer", 4),
            n_head=data.get("n_head", 4),
            n_embd=data.get("n_embd", 128),
            dropout=data.get("dropout", 0.05),
            bias=data.get("bias", False),
        )
        cfg.validate()
        return cfg


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS in float32 for numerical stability across CPU and MPS.
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (x_fp32 * inv_rms).to(dtype=x.dtype)
        return normed * self.weight


class CausalSelfAttention(nn.Module):
    """Multi-head masked self-attention preventing future token leakage."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        # Separate projections make each attention step easy to inspect.
        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.k_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.v_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        tril = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer(
            "causal_mask",
            tril.view(1, 1, config.block_size, config.block_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, embed_dim = x.shape

        # Project and split embedding dimension into (n_head, head_dim).
        q = self.q_proj(x).view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention with lower-triangular causal mask.
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (q @ k.transpose(-2, -1)) * scale
        scores = scores.masked_fill(
            self.causal_mask[:, :, :seq_len, :seq_len] == 0,
            float("-inf"),
        )
        attn_weights = F.softmax(scores, dim=-1)
        attn_dropped = self.attn_dropout(attn_weights)

        attended = attn_dropped @ v
        merged = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        return self.resid_dropout(self.out_proj(merged))

    @torch.no_grad()
    def forward_with_weights(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (output, attention_weights) without dropout in eval mode."""
        batch_size, seq_len, embed_dim = x.shape
        q = self.q_proj(x).view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (q @ k.transpose(-2, -1)) * scale
        scores = scores.masked_fill(
            self.causal_mask[:, :, :seq_len, :seq_len] == 0,
            float("-inf"),
        )
        attn_weights = F.softmax(scores, dim=-1)
        attended = attn_weights @ v
        merged = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        return self.out_proj(merged), attn_weights


class FeedForward(nn.Module):
    """Position-wise two-layer MLP with GELU nonlinearity."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        hidden_dim = 4 * config.n_embd
        self.fc_in = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.act = nn.GELU()
        self.fc_out = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc_out(self.act(self.fc_in(x))))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer decoder block with residual connections."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.n_embd)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class MiniGPT(nn.Module):
    """Decoder-only character-level Transformer language model."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layer)]
        )
        self.norm_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Tie output projection weights to input token embeddings to save parameters.
        self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)
        # Scale residual output projections for stable gradient variance across depth.
        residual_std = 0.02 / math.sqrt(2.0 * config.n_layer)
        for name, param in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("fc_out.weight"):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return total number of unique parameters (counting tied weights once)."""
        return sum(
            p.numel()
            for p in self.parameters()
            if (p.requires_grad or not trainable_only)
        )

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run a forward pass over token IDs of shape (B, T)."""
        if idx.ndim != 2:
            raise ValueError(f"Expected 2D input tensor (B, T), got shape {tuple(idx.shape)}")

        _, seq_len = idx.shape
        if seq_len == 0 or seq_len > self.config.block_size:
            raise ValueError(
                f"Sequence length T={seq_len} must be in [1, {self.config.block_size}]"
            )

        positions = torch.arange(0, seq_len, dtype=torch.long, device=idx.device)
        x = self.drop(self.token_emb(idx) + self.pos_emb(positions))

        for block in self.blocks:
            x = block(x)

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            if targets.shape != idx.shape:
                raise ValueError(
                    f"targets shape {tuple(targets.shape)} must match idx shape {tuple(idx.shape)}"
                )
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 120,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Autoregressively sample new token IDs given a non-empty (B, T) prompt."""
        if idx.ndim != 2 or idx.size(1) == 0:
            raise ValueError(
                f"Prompt idx must be 2D with T >= 1, got shape {tuple(idx.shape)}"
            )

        if max_new_tokens <= 0:
            return idx

        was_training = self.training
        self.eval()
        try:
            out = idx
            for _ in range(max_new_tokens):
                # Crop context to the model's maximum block_size window.
                idx_cond = (
                    out
                    if out.size(1) <= self.config.block_size
                    else out[:, -self.config.block_size :]
                )
                logits, _ = self(idx_cond)
                next_logits = logits[:, -1, :]

                if temperature <= 0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    scaled = next_logits / float(temperature)
                    vocab_size = scaled.size(-1)
                    if top_k is not None and 0 < top_k < vocab_size:
                        top_values, _ = torch.topk(scaled, k=int(top_k), dim=-1)
                        threshold = top_values[:, -1].unsqueeze(-1)
                        scaled = scaled.masked_fill(scaled < threshold, float("-inf"))

                    probs = F.softmax(scaled, dim=-1)
                    if generator is not None and generator.device != probs.device:
                        # Safely sample on CPU when a CPU generator is used with an MPS model.
                        next_token = torch.multinomial(
                            probs.detach().cpu(),
                            num_samples=1,
                            generator=generator,
                        ).to(out.device)
                    else:
                        next_token = torch.multinomial(
                            probs,
                            num_samples=1,
                            generator=generator,
                        )

                out = torch.cat((out, next_token), dim=1)
            return out
        finally:
            self.train(was_training)

    @torch.no_grad()
    def generate_with_autocorrect(
        self,
        idx: torch.Tensor,
        tokenizer: Any,
        max_new_tokens: int = 120,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        generator: Optional[torch.Generator] = None,
        autocorrect_enabled: bool = True,
        autocorrector: Optional[LightweightAutocorrector] = None,
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        """Autoregressively sample tokens with a post-space English autocorrect layer.

        After each space/whitespace token sampled from next-token probabilities:
        1. Extracts the previously generated word.
        2. Checks it against the lightweight English dictionary (`LightweightAutocorrector`).
        3. If unrecognized, rewrites that word in-place to the closest dictionary match.
        4. On the immediately following step, runs a fresh Transformer forward pass over
           the rewritten context so the next token's probability distribution is
           recalculated conditioned on the corrected word.
        """
        if idx.ndim != 2 or idx.size(0) != 1 or idx.size(1) == 0:
            raise ValueError(
                f"Prompt idx must have shape (1, T) with T >= 1, got {tuple(idx.shape)}"
            )

        if max_new_tokens <= 0:
            return idx, []

        if not autocorrect_enabled:
            plain_out = self.generate(
                idx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                generator=generator,
            )
            return plain_out, []

        ac = autocorrector if autocorrector is not None else get_default_autocorrector()
        allowed_chars = set(tokenizer.char_to_id.keys())
        vocab_list = tokenizer.id_to_token

        was_training = self.training
        self.eval()
        try:
            device = idx.device
            prompt_ids: list[int] = idx[0].detach().cpu().tolist()
            generated_ids: list[int] = []
            corrections: list[dict[str, Any]] = []

            max_forward_steps = max_new_tokens * 2 + 16
            step_idx = 0

            while len(generated_ids) < max_new_tokens and step_idx < max_forward_steps:
                step_idx += 1
                full_ctx = (prompt_ids + generated_ids)[-self.config.block_size :]
                idx_cond = torch.tensor([full_ctx], dtype=torch.long, device=device)

                logits, _ = self(idx_cond)
                next_logits = logits[:, -1, :]

                if temperature <= 0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    scaled = next_logits / float(temperature)
                    vocab_size = scaled.size(-1)
                    if top_k is not None and 0 < top_k < vocab_size:
                        top_values, _ = torch.topk(scaled, k=int(top_k), dim=-1)
                        threshold = top_values[:, -1].unsqueeze(-1)
                        scaled = scaled.masked_fill(scaled < threshold, float("-inf"))

                    probs = F.softmax(scaled, dim=-1)
                    if generator is not None and generator.device != probs.device:
                        next_token = torch.multinomial(
                            probs.detach().cpu(),
                            num_samples=1,
                            generator=generator,
                        ).to(device)
                    else:
                        next_token = torch.multinomial(
                            probs,
                            num_samples=1,
                            generator=generator,
                        )

                sampled_id = int(next_token.item())
                generated_ids.append(sampled_id)

                sampled_str = (
                    vocab_list[sampled_id]
                    if 0 <= sampled_id < len(vocab_list)
                    else ""
                )

                # Word-boundary gate: trigger right after space (or newline/tab) is sampled.
                if (
                    sampled_str in (" ", "\n", "\t")
                    and (max_forward_steps - step_idx) > (max_new_tokens - len(generated_ids))
                ):
                    gen_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
                    rewritten_text, event = ac.correct_last_word_after_space(
                        gen_text,
                        allowed_chars=allowed_chars,
                        max_total_len=max_new_tokens,
                    )
                    if event is not None and event.changed:
                        rewritten_ids = tokenizer.encode(
                            rewritten_text, add_bos=False, add_eos=False
                        )
                        if 0 < len(rewritten_ids) <= max_new_tokens:
                            generated_ids = rewritten_ids
                            corrections.append(
                                {
                                    "step": step_idx,
                                    "original": event.original_token,
                                    "corrected": event.corrected_token,
                                    "original_word": event.original_word,
                                    "corrected_word": event.corrected_word,
                                    "edit_distance": event.edit_distance,
                                    "delimiter": sampled_str,
                                }
                            )

            out_tensor = torch.tensor(
                [prompt_ids + generated_ids[:max_new_tokens]],
                dtype=torch.long,
                device=device,
            )
            return out_tensor, corrections
        finally:
            self.train(was_training)

    @staticmethod
    def _pool_neurons(vec_1d: torch.Tensor, groups: int) -> list[float]:
        """Pool a 1D activation vector into exactly `groups` normalized [0, 1] intensities."""
        vec = vec_1d.detach().float().cpu().flatten()
        if vec.numel() < groups:
            vec = F.interpolate(
                vec.view(1, 1, -1), size=groups, mode="linear", align_corners=False
            ).flatten()
        chunks = torch.tensor_split(vec, groups)
        rms_vals = [float(torch.sqrt(c.pow(2).mean() + 1e-8).item()) for c in chunks]
        peak = max(max(rms_vals, default=1e-6), 1e-6)
        return [round(min(1.0, v / peak), 4) for v in rms_vals]

    @torch.no_grad()
    def inspect_state(
        self,
        idx: torch.Tensor,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        neuron_groups: int = 12,
        top_n_preds: int = 10,
    ) -> dict[str, Any]:
        """Run one instrumented forward pass and return live neuron & next-token state."""
        if idx.ndim != 2 or idx.size(1) == 0:
            raise ValueError(f"Expected 2D non-empty idx, got {tuple(idx.shape)}")

        was_training = self.training
        self.eval()
        try:
            idx_cond = (
                idx
                if idx.size(1) <= self.config.block_size
                else idx[:, -self.config.block_size :]
            )
            _, seq_len = idx_cond.shape
            positions = torch.arange(0, seq_len, dtype=torch.long, device=idx_cond.device)

            x = self.token_emb(idx_cond) + self.pos_emb(positions)
            emb_neurons = self._pool_neurons(x[0, -1], neuron_groups)

            layers_info: list[dict[str, Any]] = [
                {
                    "name": "Embed",
                    "kind": "embedding",
                    "neurons": emb_neurons,
                    "active_ratio": round(
                        float((x[0, -1].abs() > 0.02).float().mean().item()), 3
                    ),
                }
            ]

            attn_heads_last: list[list[float]] = []
            tail_len = min(seq_len, 16)

            for layer_idx, block in enumerate(self.blocks):
                normed1 = block.norm1(x)
                attn_out, attn_w = block.attn.forward_with_weights(normed1)
                x = x + attn_out

                normed2 = block.norm2(x)
                ffn_hidden = block.ffn.act(block.ffn.fc_in(normed2))
                ffn_out = block.ffn.fc_out(ffn_hidden)
                x = x + ffn_out

                last_hidden = ffn_hidden[0, -1]
                pooled = self._pool_neurons(last_hidden, neuron_groups)
                active_ratio = float((last_hidden > 0.0).float().mean().item())
                head_strengths = [
                    round(float(attn_w[0, h, -1, -tail_len:].max().item()), 4)
                    for h in range(self.config.n_head)
                ]

                if layer_idx == len(self.blocks) - 1:
                    for h in range(self.config.n_head):
                        row = attn_w[0, h, -1, -tail_len:].detach().float().cpu().tolist()
                        attn_heads_last.append([round(float(v), 4) for v in row])

                layers_info.append(
                    {
                        "name": f"Block {layer_idx + 1}",
                        "kind": "transformer",
                        "neurons": pooled,
                        "active_ratio": round(active_ratio, 3),
                        "head_peaks": head_strengths,
                    }
                )

            x_final = self.norm_f(x)
            logits = self.lm_head(x_final)
            next_logits = logits[0, -1, :].detach().float()

            safe_temp = max(0.05, float(temperature))
            scaled = next_logits / safe_temp
            vocab_size = scaled.size(-1)
            if top_k is not None and 0 < int(top_k) < vocab_size:
                top_vals, _ = torch.topk(scaled, k=int(top_k), dim=-1)
                threshold = top_vals[-1]
                scaled = scaled.masked_fill(scaled < threshold, float("-inf"))

            probs = F.softmax(scaled, dim=-1).cpu()
            raw_logits_cpu = next_logits.cpu()

            # Pool output vocabulary probabilities into `neuron_groups` output nodes
            out_neurons = self._pool_neurons(probs, neuron_groups)
            layers_info.append(
                {
                    "name": "Output",
                    "kind": "head",
                    "neurons": out_neurons,
                    "active_ratio": round(float((probs > (1.0 / vocab_size)).float().mean().item()), 3),
                }
            )

            # Compute distribution entropy in bits
            nonzero = probs[probs > 1e-12]
            entropy_bits = float(-(nonzero * torch.log2(nonzero)).sum().item())

            k_show = min(int(top_n_preds), vocab_size)
            top_probs, top_ids = torch.topk(probs, k=k_show, dim=-1)
            predictions = [
                {
                    "token_id": int(tid),
                    "prob": round(float(tp), 5),
                    "logit": round(float(raw_logits_cpu[int(tid)].item()), 3),
                }
                for tp, tid in zip(top_probs.tolist(), top_ids.tolist())
            ]

            return {
                "seq_len": int(seq_len),
                "tail_len": int(tail_len),
                "entropy_bits": round(entropy_bits, 3),
                "layers": layers_info,
                "attention_heads": attn_heads_last,
                "top_predictions": predictions,
            }
        finally:
            self.train(was_training)
