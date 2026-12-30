"""Small PyTorch Transformer LM benchmark for comparing tokenizers downstream."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from atom_tokenizer.evaluation.baselines import TokenizerAdapter


@dataclass(slots=True)
class LMConfig:
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    block_size: int = 128
    batch_size: int = 16
    steps: int = 120
    lr: float = 3e-3
    seed: int = 42


@dataclass(slots=True)
class LMEvalResult:
    tokenizer_name: str
    vocab_size: int
    train_tokens: int
    val_tokens: int
    val_bytes: int
    train_bytes_seen: int
    final_train_loss: float
    val_token_loss: float
    val_bits_per_byte: float
    val_byte_perplexity: float
    approx_train_flops: float
    train_time_sec: float
    inference_tokens_per_sec: float
    inference_bytes_per_sec: float
    context_bytes_per_window: float
    loss_curve: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        mask = torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, block_size)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyTransformerLM(nn.Module):
    """Compact causal Transformer LM for tokenizer downstream comparison."""

    def __init__(self, vocab_size: int, cfg: LMConfig) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.block_size) for _ in range(cfg.n_layers)]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


def _encode_stream(adapter: TokenizerAdapter, docs: Sequence[str]) -> tuple[torch.Tensor, int]:
    ids: list[int] = []
    total_bytes = 0
    for d in docs:
        total_bytes += len(d.encode("utf-8")) + 1
        ids.extend(adapter.encode(d + "\n"))
    return torch.tensor(ids, dtype=torch.long), total_bytes


def run_lm_benchmark(
    adapter: TokenizerAdapter,
    train_docs: Sequence[str],
    val_docs: Sequence[str],
    cfg: LMConfig | None = None,
) -> LMEvalResult:
    """Train an identical TinyTransformerLM for ``adapter`` and report normalized metrics."""
    cfg = cfg or LMConfig()
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ids, train_bytes = _encode_stream(adapter, train_docs)
    val_ids, val_bytes = _encode_stream(adapter, val_docs)

    if len(train_ids) <= cfg.block_size + 1 or len(val_ids) <= cfg.block_size + 1:
        raise ValueError("Corpus too small for the configured LM block_size.")

    train_ids = train_ids.to(device)
    val_ids = val_ids.to(device)

    model = TinyTransformerLM(adapter.vocab_size, cfg).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)

    def get_batch(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ix = torch.randint(0, len(data) - cfg.block_size - 1, (cfg.batch_size,), device=device)
        x = torch.stack([data[i : i + cfg.block_size] for i in ix])
        y = torch.stack([data[i + 1 : i + 1 + cfg.block_size] for i in ix])
        return x, y

    loss_curve: list[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_start = time.perf_counter()
    model.train()
    for step in range(cfg.steps):
        xb, yb = get_batch(train_ids)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(xb, yb)
        assert loss is not None
        loss.backward()
        optimizer.step()
        if (step + 1) % max(1, cfg.steps // 10) == 0 or step == cfg.steps - 1:
            loss_curve.append(float(loss.item()))
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - t_start

    # Deterministic validation pass over non-overlapping chunks
    model.eval()
    total_nll = 0.0
    eval_tokens = 0
    with torch.no_grad():
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_inf = time.perf_counter()
        for start in range(0, len(val_ids) - cfg.block_size - 1, cfg.block_size):
            xb = val_ids[start : start + cfg.block_size].unsqueeze(0)
            yb = val_ids[start + 1 : start + 1 + cfg.block_size].unsqueeze(0)
            _, loss = model(xb, yb)
            assert loss is not None
            total_nll += float(loss.item()) * cfg.block_size
            eval_tokens += cfg.block_size
        if device.type == "cuda":
            torch.cuda.synchronize()
        inf_time = max(time.perf_counter() - t_inf, 1e-9)

    val_token_loss = total_nll / max(eval_tokens, 1)
    # Scale total NLL proportionally if val_ids had a remainder
    scale = len(val_ids) / max(eval_tokens, 1)
    scaled_nll = total_nll * scale
    bpb = scaled_nll / (max(val_bytes, 1) * math.log(2.0))
    byte_ppl = math.exp(min(scaled_nll / max(val_bytes, 1), 50.0))

    tokens_seen = cfg.steps * cfg.batch_size * cfg.block_size
    approx_flops = 6.0 * num_params * tokens_seen
    train_bytes_per_tok = train_bytes / max(len(train_ids), 1)
    train_bytes_seen = int(round(tokens_seen * train_bytes_per_tok))
    bytes_per_tok = val_bytes / max(len(val_ids), 1)

    return LMEvalResult(
        tokenizer_name=adapter.name,
        vocab_size=adapter.vocab_size,
        train_tokens=len(train_ids),
        val_tokens=len(val_ids),
        val_bytes=val_bytes,
        train_bytes_seen=train_bytes_seen,
        final_train_loss=loss_curve[-1],
        val_token_loss=val_token_loss,
        val_bits_per_byte=bpb,
        val_byte_perplexity=byte_ppl,
        approx_train_flops=approx_flops,
        train_time_sec=train_time,
        inference_tokens_per_sec=eval_tokens / inf_time,
        inference_bytes_per_sec=(eval_tokens * bytes_per_tok) / inf_time,
        context_bytes_per_window=cfg.block_size * bytes_per_tok,
        loss_curve=loss_curve,
    )
