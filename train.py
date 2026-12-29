"""
Controlled Transformer Trainer for the 4-Arm Factorized BPE Scaling Study.

Key fairness guarantees:
  1. Strictly matched non-embedding parameters (identical depth/width/heads across all 4 arms).
  2. Exact lossless Bits Per Byte (BPB) on identical 4,096-byte UTF-8 windows across
     English, Code, and Multilingual held-out sets (with BOS prepend so 100% of bytes are scored).
  3. Simultaneous tracking of Bytes Seen, Non-Embedding FLOPs (frontier-scale proxy),
     and Total FLOPs (small-scale proxy) at every checkpoint.
  4. Multi-epoch Data-Wall support (--max-train-bytes truncates each arm at the EXACT same
     document boundary using the saved byte index).
  5. Built-in end-of-run diagnostic probes (Case/Boundary Consistency & Spelling/Code Editing).

Works on CUDA (H100 bf16 + torch.compile + FlashAttention SDPA), Apple Silicon MPS, and CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizer_suite import ARM_NAMES, ArmTokenizer, normalize_text

# ---------------------------------------------------------------------------
# Model Presets (strictly identical trunk across all 4 arms)
# ---------------------------------------------------------------------------

MODEL_PRESETS = {
    "smoke": dict(n_layer=4, n_head=4, d_model=256, seq_len=256),
    "50m": dict(n_layer=12, n_head=9, d_model=576, seq_len=1024),   # ~47.8M non-emb
    "150m": dict(n_layer=16, n_head=14, d_model=896, seq_len=1024), # ~154M non-emb
    "350m": dict(n_layer=24, n_head=16, d_model=1024, seq_len=1024), # ~302M non-emb
}


@dataclass
class GPTConfig:
    vocab_size: int
    n_layer: int
    n_head: int
    d_model: int
    seq_len: int
    tie_embeddings: bool = True
    rope_theta: float = 10000.0

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_head == 0
        return self.d_model // self.n_head

    @property
    def mlp_hidden(self) -> int:
        # Standard SwiGLU 8/3 * d_model rounded up to multiple of 64
        raw = int((8 * self.d_model) / 3)
        return ((raw + 63) // 64) * 64


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


def _build_rope_cache(seq_len: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, head_dim // 2)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    cos_t = cos[:, :, : x.shape[2], :].to(x.dtype)
    sin_t = sin[:, :, : x.shape[2], :].to(x.dtype)
    return torch.cat((x1 * cos_t - x2 * sin_t, x1 * sin_t + x2 * cos_t), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.proj._is_residual_proj = True

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        h = cfg.mlp_hidden
        self.w12 = nn.Linear(cfg.d_model, 2 * h, bias=False)
        self.w3 = nn.Linear(h, cfg.d_model, bias=False)
        self.w3._is_residual_proj = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), cos, sin)
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.wte.weight

        self._rope_len = 0
        self.register_buffer("rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("rope_sin", torch.empty(0), persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            std = 0.02
            if getattr(module, "_is_residual_proj", False):
                std = 0.02 / math.sqrt(2 * self.cfg.n_layer)
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _ensure_rope(self, seq_len: int, device: torch.device) -> None:
        if seq_len > self._rope_len or self.rope_cos.device != device:
            new_len = max(seq_len, self.cfg.seq_len, 2048)
            cos, sin = _build_rope_cache(new_len, self.cfg.head_dim, self.cfg.rope_theta, device)
            self.rope_cos = cos
            self.rope_sin = sin
            self._rope_len = new_len

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        self._ensure_rope(T, idx.device)
        x = self.wte(idx)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
                reduction=reduction,
            )
        return logits, loss

    def param_counts(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.wte.weight.numel()
        if not self.cfg.tie_embeddings:
            emb += self.lm_head.weight.numel()
        return {
            "n_total_params": total,
            "n_emb_params": emb,
            "n_non_emb_params": total - emb,
        }


# ---------------------------------------------------------------------------
# Sharded Token Stream with Exact Document-Aligned Byte-Wall Truncation
# ---------------------------------------------------------------------------

class TokenStreamLoader:
    def __init__(
        self,
        bin_path: Path,
        byte_index_path: Path,
        seq_len: int,
        batch_size: int,
        max_train_bytes: int | None = None,
        seed: int = 1337,
    ):
        raw = np.memmap(bin_path, dtype=np.uint16, mode="r")
        idx = np.load(byte_index_path)  # shape (K, 2): [cum_bytes, cum_tokens]

        if max_train_bytes is not None and max_train_bytes > 0:
            # Slice at the EXACT same document checkpoint across all 4 arms!
            pos = int(np.searchsorted(idx[:, 0], max_train_bytes, side="left"))
            pos = min(pos, len(idx) - 1)
            eff_bytes = int(idx[pos, 0])
            eff_tokens = int(idx[pos, 1])
            self.data = raw[:eff_tokens]
            self.unique_bytes = eff_bytes
            self.unique_tokens = eff_tokens
        else:
            self.data = raw
            self.unique_bytes = int(idx[-1, 0])
            self.unique_tokens = len(raw)

        assert self.unique_tokens > seq_len + 2, (
            f"Training slice too short ({self.unique_tokens} tok) for seq_len={seq_len}"
        )
        self.bytes_per_token = self.unique_bytes / self.unique_tokens
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

        # Sequential epoch-aware cursor over non-overlapping chunks (shuffled per epoch)
        self.n_chunks = (self.unique_tokens - 1) // seq_len
        self.order = np.arange(self.n_chunks, dtype=np.int64)
        self.rng.shuffle(self.order)
        self.cursor = 0
        self.epoch = 0

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        xs = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        for b in range(self.batch_size):
            if self.cursor >= self.n_chunks:
                self.epoch += 1
                self.rng.shuffle(self.order)
                self.cursor = 0
            start = int(self.order[self.cursor]) * self.seq_len
            self.cursor += 1
            chunk = self.data[start : start + self.seq_len + 1].astype(np.int64)
            xs[b] = chunk[:-1]
            ys[b] = chunk[1:]
        return (
            torch.from_numpy(xs).to(device, non_blocking=True),
            torch.from_numpy(ys).to(device, non_blocking=True),
        )


# ---------------------------------------------------------------------------
# Exact Lossless Bits Per Byte (BPB) Evaluator (Iso-Byte & Iso-Token)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_validation(
    model: GPT,
    val_dir: Path,
    arm_name: str,
    eot_id: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    max_eval_ctx: int = 2048,
    max_windows_per_dom: int | None = None,
) -> dict[str, float]:
    """
    Evaluate exact lossless BPB on identical 4,096-byte UTF-8 windows across
    english, code, and multilingual validation sets.

    Prepends `eot_id` as BOS to every window so 100.0% of bytes (including byte 0)
    are scored fairly across all 4 tokenizers. If any window exceeds `max_eval_ctx`,
    uses clean strided evaluation (stride = max_eval_ctx // 2) so zero bytes are dropped.
    """
    model.eval()
    results: dict[str, float] = {}
    tot_nll_all = 0.0
    tot_bytes_all = 0
    tot_toks_all = 0

    for dom in ("english", "code", "multilingual"):
        windows = json.loads((val_dir / f"{arm_name}_{dom}.json").read_text())
        if max_windows_per_dom is not None:
            windows = windows[:max_windows_per_dom]

        dom_nll = 0.0
        dom_bytes = 0
        dom_toks = 0

        # Separate windows that fit in a single forward pass (batched for ~25x GPU speedup)
        # from any rare dense window > max_eval_ctx (exact strided evaluation).
        short_seqs: list[list[int]] = []
        long_seqs: list[list[int]] = []
        for w in windows:
            ids: list[int] = w["ids"]
            if not ids:
                continue
            dom_bytes += int(w["utf8_bytes"])
            dom_toks += len(ids)
            seq = [eot_id] + ids
            if len(ids) <= max_eval_ctx:
                short_seqs.append(seq)
            else:
                long_seqs.append(seq)

        # Sort short sequences by length to minimize padding waste, then batch at 32.
        short_seqs.sort(key=len)
        EVAL_BS = 32
        for bi in range(0, len(short_seqs), EVAL_BS):
            batch = short_seqs[bi : bi + EVAL_BS]
            max_len = max(len(s) - 1 for s in batch)
            bs = len(batch)
            x = torch.full((bs, max_len), eot_id, dtype=torch.long, device=device)
            y = torch.full((bs, max_len), -100, dtype=torch.long, device=device)
            for row_i, s in enumerate(batch):
                L = len(s) - 1
                x[row_i, :L] = torch.tensor(s[:-1], dtype=torch.long, device=device)
                y[row_i, :L] = torch.tensor(s[1:], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                _, loss_sum = model(x, y, reduction="sum")
            dom_nll += float(loss_sum.item())

        for seq in long_seqs:
            n_targets = len(seq) - 1
            stride = max_eval_ctx // 2
            scored = 0
            while scored < n_targets:
                end = min(scored + stride, n_targets) if scored > 0 else min(max_eval_ctx, n_targets)
                start = max(0, end - max_eval_ctx)
                sub_x = seq[start:end]
                sub_y = seq[start + 1 : end + 1]
                score_offset = scored - start
                x = torch.tensor(sub_x, dtype=torch.long, device=device).unsqueeze(0)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    logits, _ = model(x)
                logits_slice = logits[0, score_offset:, :].float()
                y_slice = torch.tensor(sub_y[score_offset:], dtype=torch.long, device=device)
                dom_nll += float(F.cross_entropy(logits_slice, y_slice, reduction="sum").item())
                scored = end

        bpb = dom_nll / (dom_bytes * math.log(2.0))
        results[f"bpb_{dom}"] = round(bpb, 5)
        results[f"nll_tok_{dom}"] = round(dom_nll / max(dom_toks, 1), 5)
        tot_nll_all += dom_nll
        tot_bytes_all += dom_bytes
        tot_toks_all += dom_toks

    results["bpb_overall"] = round(tot_nll_all / (tot_bytes_all * math.log(2.0)), 5)
    # Canonical 70/25/5 domain-weighted BPB (invariant to val file sizes)
    results["bpb_weighted"] = round(
        0.70 * results["bpb_english"] + 0.25 * results["bpb_code"] + 0.05 * results["bpb_multilingual"],
        5,
    )
    model.train()
    return results


# ---------------------------------------------------------------------------
# End-of-Run Diagnostic Probes (Case Consistency & Spelling/Code Editing)
# ---------------------------------------------------------------------------

CASE_PROBE_WORDS = [
    "algorithm", "mountain", "language", "database", "molecule", "velocity", "calendar",
    "spectrum", "protocol", "membrane", "fraction", "electron", "triangle", "horizon",
    "momentum", "compiler", "gradient", "currency", "symmetry", "bacteria", "theorem",
    "cylinder", "sequence", "catalyst", "artifact", "equation", "diameter", "interval",
    "software", "hardware", "network", "particle", "function", "variable", "solution",
    "material", "electric", "chemical", "physical", "magnetic", "acoustic", "pressure",
    "distance", "altitude", "latitude", "organism", "skeleton", "nutrient", "velocity",
    "strategy",
]

SPELLING_EDIT_ITEMS = [
    ("Correct the spelling: recieve -> ", "receive"),
    ("Correct the spelling: seperate -> ", "separate"),
    ("Correct the spelling: occured -> ", "occurred"),
    ("Correct the spelling: accomodate -> ", "accommodate"),
    ("Correct the spelling: definatly -> ", "definitely"),
    ("Correct the spelling: enviroment -> ", "environment"),
    ("Correct the spelling: independant -> ", "independent"),
    ("Correct the spelling: goverment -> ", "government"),
    ("Correct the spelling: knowledgable -> ", "knowledgeable"),
    ("Correct the spelling: neccessary -> ", "necessary"),
    ("Spell 'python' with hyphens: ", "p-y-t-h-o-n"),
    ("Spell 'matrix' with hyphens: ", "m-a-t-r-i-x"),
    ("Spell 'vector' with hyphens: ", "v-e-c-t-o-r"),
    ("Spell 'kernel' with hyphens: ", "k-e-r-n-e-l"),
    ("Spell 'tensor' with hyphens: ", "t-e-n-s-o-r"),
    ("Reverse 'planet': ", "tenalp"),
    ("Reverse 'bridge': ", "egdirb"),
    ("Reverse 'stream': ", "maerts"),
    ("Reverse 'coding': ", "gnidoc"),
    ("Reverse 'signal': ", "langis"),
]

CODE_EDIT_ITEMS = [
    ("Bug:\nif x = 5:\n    print(x)\nFix:\nif ", "x == 5:\n    print(x)"),
    ("Bug:\ndef add(a, b)\n    return a + b\nFix:\ndef ", "add(a, b):\n    return a + b"),
    ("Bug:\nfor i in range(10)\n    total += i\nFix:\nfor ", "i in range(10):\n    total += i"),
    ("Bug:\nreturn result.apend(item)\nFix:\nreturn ", "result.append(item)"),
    ("Bug:\nimport numpi as np\nFix:\nimport ", "numpy as np"),
    ("Bug:\nvalues = [x * 2 for x in items if x > ]\nFix:\nvalues = ", "[x * 2 for x in items if x > 0]"),
    ("Bug:\ndef get_name(user):\n    return user['nmae']\nFix:\ndef get_name(user):\n    return ", "user['name']"),
    ("Bug:\nif count != None:\n    return True\nFix:\nif ", "count is not None:\n    return True"),
    ("Bug:\nclass Node:\n    def init(self, val):\nFix:\nclass Node:\n    def ", "__init__(self, val):"),
    ("Bug:\nwith open(path, 'r') as f\n    data = f.read()\nFix:\nwith ", "open(path, 'r') as f:\n    data = f.read()"),
]


@torch.no_grad()
def _score_span_nll(
    model: GPT,
    arm: ArmTokenizer,
    prefix: str,
    target: str,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[float, int]:
    """
    Compute exact conditional NLL of `target` given `prefix` via:
      NLL(prefix + target) - NLL(prefix)
    Works identically even when a tokenizer merges across the prefix/target boundary!
    """
    p_norm = normalize_text(prefix)
    full_norm = normalize_text(prefix + target)
    target_bytes = len(full_norm.encode("utf-8")) - len(p_norm.encode("utf-8"))

    def total_nll(s: str) -> float:
        ids = arm.encode(s, already_normalized=True)
        seq = [arm.eot_id] + ids
        x = torch.tensor(seq[:-1], dtype=torch.long, device=device).unsqueeze(0)
        y = torch.tensor(seq[1:], dtype=torch.long, device=device).unsqueeze(0)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            _, loss_sum = model(x, y, reduction="sum")
        return float(loss_sum.item())

    return total_nll(full_norm) - total_nll(p_norm), target_bytes


@torch.no_grad()
def run_diagnostic_probes(
    model: GPT,
    arm: ArmTokenizer,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, float]:
    model.eval()

    # Probe 1: Case & Boundary Consistency across 4 surface forms of identical words
    by_form: dict[str, list[float]] = {k: [] for k in ("lower_mid", "title_start", "after_colon", "in_parens")}
    per_word_spreads: list[float] = []
    for w in CASE_PROBE_WORDS:
        W = w[0].upper() + w[1:]
        templates = {
            "lower_mid": ("The concept of ", w),
            "title_start": ("", W),
            "after_colon": ("Topic: ", w),
            "in_parens": ("Example (", w),
        }
        bpbs = []
        for k, (pre, tgt) in templates.items():
            nll, nb = _score_span_nll(model, arm, pre, tgt, device, amp_dtype)
            bpb = nll / (max(nb, 1) * math.log(2.0))
            by_form[k].append(bpb)
            bpbs.append(bpb)
        per_word_spreads.append(max(bpbs) - min(bpbs))

    # Probe 2a: Spelling & character editing BPB
    sp_nll, sp_bytes = 0.0, 0
    for pre, tgt in SPELLING_EDIT_ITEMS:
        nll, nb = _score_span_nll(model, arm, pre, tgt, device, amp_dtype)
        sp_nll += nll
        sp_bytes += nb

    # Probe 2b: Single-line Python bug-fix BPB
    cd_nll, cd_bytes = 0.0, 0
    for pre, tgt in CODE_EDIT_ITEMS:
        nll, nb = _score_span_nll(model, arm, pre, tgt, device, amp_dtype)
        cd_nll += nll
        cd_bytes += nb

    model.train()
    return {
        "probe_case_lower_mid_bpb": round(float(np.mean(by_form["lower_mid"])), 5),
        "probe_case_title_start_bpb": round(float(np.mean(by_form["title_start"])), 5),
        "probe_case_after_colon_bpb": round(float(np.mean(by_form["after_colon"])), 5),
        "probe_case_in_parens_bpb": round(float(np.mean(by_form["in_parens"])), 5),
        "probe_case_mean_spread_bpb": round(float(np.mean(per_word_spreads)), 5),
        "probe_spelling_char_bpb": round(sp_nll / (sp_bytes * math.log(2.0)), 5),
        "probe_code_edit_bpb": round(cd_nll / (cd_bytes * math.log(2.0)), 5),
    }


# ---------------------------------------------------------------------------
# LR Schedule (Cosine or Warmup-Stable-Decay WSD)
# ---------------------------------------------------------------------------

def get_lr(
    step: int,
    total_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    schedule: str,
) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    if step >= total_steps:
        return min_lr
    if schedule == "wsd":
        decay_steps = max(1, int(0.10 * total_steps))
        stable_end = total_steps - decay_steps
        if step < stable_end:
            return max_lr
        prog = (step - stable_end) / decay_steps
        return max_lr + (min_lr - max_lr) * prog
    # Cosine decay
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * prog))
    return min_lr + coeff * (max_lr - min_lr)


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------

def select_device(req: str) -> tuple[torch.device, torch.dtype | None]:
    if req == "auto":
        if torch.cuda.is_available():
            req = "cuda"
        elif torch.backends.mps.is_available():
            req = "mps"
        else:
            req = "cpu"
    device = torch.device(req)
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif device.type == "mps":
        # fp32 on MPS is rock-solid for smoke tests; bf16 on MPS can have edge ops
        amp_dtype = None
    else:
        amp_dtype = None
    return device, amp_dtype


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((data_dir / "dataset_meta.json").read_text())
    arm_info = meta["train_arms"][args.arm]
    arm_tok = ArmTokenizer.load(data_dir / "tokenizers", args.arm)

    device, amp_dtype = select_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    preset = MODEL_PRESETS[args.model]
    seq_len = args.seq_len if args.seq_len is not None else preset["seq_len"]
    cfg = GPTConfig(
        vocab_size=arm_tok.vocab_size,
        n_layer=preset["n_layer"],
        n_head=preset["n_head"],
        d_model=preset["d_model"],
        seq_len=seq_len,
        tie_embeddings=not args.no_tie_embeddings,
    )

    model = GPT(cfg).to(device)
    pcounts = model.param_counts()

    # Exact FLOPs per training token (fwd + bwd)
    flops_per_tok_non_emb = 6 * pcounts["n_non_emb_params"] + 12 * cfg.n_layer * cfg.d_model * seq_len
    flops_per_tok_total = flops_per_tok_non_emb + 6 * cfg.vocab_size * cfg.d_model

    # Data loader (supports exact document-aligned --max-train-bytes for Data-Wall regime)
    loader = TokenStreamLoader(
        bin_path=data_dir / "train" / f"{args.arm}.bin",
        byte_index_path=data_dir / "train" / f"{args.arm}_byte_index.npy",
        seq_len=seq_len,
        batch_size=args.micro_batch_size,
        max_train_bytes=args.max_train_bytes,
        seed=args.seed,
    )

    tokens_per_step = args.micro_batch_size * args.grad_accum * seq_len
    bytes_per_step = tokens_per_step * loader.bytes_per_token

    # Determine total steps from explicit budget
    if args.max_steps is not None:
        total_steps = args.max_steps
    elif args.target_bytes is not None:
        total_steps = max(1, int(math.ceil(args.target_bytes / bytes_per_step)))
    elif args.target_non_emb_flops is not None:
        total_steps = max(1, int(math.ceil(args.target_non_emb_flops / (tokens_per_step * flops_per_tok_non_emb))))
    else:
        # Default: 1 full pass over the unique training slice
        total_steps = max(1, int(math.ceil(loader.unique_tokens / tokens_per_step)))

    warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))
    eval_every = args.eval_every if args.eval_every is not None else max(1, total_steps // 10)
    max_eval_ctx = args.max_eval_ctx if args.max_eval_ctx is not None else seq_len
    if max_eval_ctx > seq_len:
        print(f"  WARNING: clamping max_eval_ctx ({max_eval_ctx}) to training seq_len ({seq_len}) to prevent RoPE OOD.")
        max_eval_ctx = seq_len

    # Optimizer (decoupled weight decay on 2D weights only)
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    use_fused = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=use_fused,
    )

    compiled_model: nn.Module = model
    if args.compile and device.type == "cuda":
        compiled_model = torch.compile(model)

    run_config = {
        "arm": args.arm,
        "model_preset": args.model,
        "gpt_config": asdict(cfg),
        "param_counts": pcounts,
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "tokens_per_step": tokens_per_step,
        "bytes_per_token": loader.bytes_per_token,
        "unique_train_bytes": loader.unique_bytes,
        "unique_train_tokens": loader.unique_tokens,
        "total_steps": total_steps,
        "planned_tokens": total_steps * tokens_per_step,
        "planned_bytes": int(total_steps * bytes_per_step),
        "planned_epochs": (total_steps * tokens_per_step) / loader.unique_tokens,
        "flops_per_tok_non_emb": flops_per_tok_non_emb,
        "flops_per_tok_total": flops_per_tok_total,
        "lr": args.lr,
        "lr_schedule": args.lr_schedule,
        "seed": args.seed,
        "max_train_bytes": args.max_train_bytes,
    }
    (out_dir / "config.json").write_text(json.dumps(run_config, indent=2))

    print(f"=== Training Arm [{args.arm}] | Model={args.model} | Device={device} ({amp_dtype}) ===")
    print(
        f"  Params  : non_emb={pcounts['n_non_emb_params']/1e6:.2f}M | "
        f"emb={pcounts['n_emb_params']/1e6:.2f}M | total={pcounts['n_total_params']/1e6:.2f}M"
    )
    print(
        f"  Data    : unique={loader.unique_bytes/1e6:.2f} MB ({loader.unique_tokens:,} tok, "
        f"{loader.bytes_per_token:.3f} B/tok)"
    )
    print(
        f"  Budget  : {total_steps} steps x {tokens_per_step:,} tok = "
        f"{total_steps * tokens_per_step / 1e6:.2f}M tok "
        f"({total_steps * bytes_per_step / 1e6:.1f} MB, {run_config['planned_epochs']:.2f} epochs)"
    )

    log_path = out_dir / "metrics.jsonl"
    log_f = log_path.open("w", encoding="utf-8")

    def log_eval(step: int, train_loss: float | None, wall_sec: float) -> dict:
        tokens_seen = step * tokens_per_step
        bytes_seen = tokens_seen * loader.bytes_per_token
        eval_res = evaluate_validation(
            model=model,
            val_dir=data_dir / "val",
            arm_name=args.arm,
            eot_id=arm_tok.eot_id,
            device=device,
            amp_dtype=amp_dtype,
            max_eval_ctx=max_eval_ctx,
            max_windows_per_dom=args.max_val_windows,
        )
        rec = {
            "step": step,
            "tokens_seen": tokens_seen,
            "bytes_seen": int(round(bytes_seen)),
            "epochs_seen": round(tokens_seen / loader.unique_tokens, 4),
            "non_emb_flops": float(tokens_seen * flops_per_tok_non_emb),
            "total_flops": float(tokens_seen * flops_per_tok_total),
            "wall_sec": round(wall_sec, 2),
            "train_loss_tok": round(train_loss, 5) if train_loss is not None else None,
            **eval_res,
        }
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        print(
            f"  [step {step:5d}/{total_steps}] "
            f"bytes={bytes_seen/1e6:7.1f}MB | "
            f"neFLOP={rec['non_emb_flops']:.2e} | "
            f"BPB(all={rec['bpb_weighted']:.4f}, eng={rec['bpb_english']:.4f}, "
            f"code={rec['bpb_code']:.4f}, multi={rec['bpb_multilingual']:.4f}) | "
            f"{wall_sec:5.1f}s"
        )
        return rec

    t0 = time.time()
    # Step-0 baseline eval
    log_eval(0, None, 0.0)

    running_loss = 0.0
    loss_count = 0

    for step in range(1, total_steps + 1):
        lr = get_lr(step - 1, total_steps, args.lr, args.lr * 0.1, warmup_steps, args.lr_schedule)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = loader.next_batch(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                _, loss = compiled_model(x, y)
                loss = loss / args.grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        running_loss += step_loss
        loss_count += 1

        if step % eval_every == 0 or step == total_steps:
            avg_loss = running_loss / max(loss_count, 1)
            running_loss = 0.0
            loss_count = 0
            log_eval(step, avg_loss, time.time() - t0)

    log_f.close()

    # Run end-of-training diagnostic probes
    print("  Running diagnostic probes (case/boundary consistency & spelling/code editing)...")
    probes = run_diagnostic_probes(model, arm_tok, device, amp_dtype)
    (out_dir / "probes.json").write_text(json.dumps(probes, indent=2))
    print(f"  Probes: {probes}")

    if args.save_checkpoint:
        torch.save({"model": model.state_dict(), "config": run_config}, out_dir / "checkpoint.pt")
    print(f"=== Finished Arm [{args.arm}] in {time.time() - t0:.1f}s ===")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train one arm of the 4-arm Factorized BPE scaling study.")
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--arm", choices=list(ARM_NAMES), required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--model", choices=list(MODEL_PRESETS.keys()), default="50m")
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--micro-batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--lr-schedule", choices=("cosine", "wsd"), default="wsd")
    p.add_argument("--warmup-steps", type=int, default=200)
    # Budget controls (mutually optional; precedence: max-steps > target-bytes > target-non-emb-flops > 1 epoch)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--target-bytes", type=int, default=None)
    p.add_argument("--target-non-emb-flops", type=float, default=None)
    # Data-wall cap (exact document-aligned truncation of unique training bytes)
    p.add_argument("--max-train-bytes", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--max-eval-ctx", type=int, default=None)
    p.add_argument("--max-val-windows", type=int, default=None)
    p.add_argument("--no-tie-embeddings", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--save-checkpoint", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
