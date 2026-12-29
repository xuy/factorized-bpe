"""
Shell Transplantation Experiment: Hot-Swapping Pretrained Qwen2.5-1.5B onto Factorized BPE.

Tests a fundamental mechanistic question about Transformers:
  Do a pretrained LLM's middle layers (~80-86% of the trunk) operate in a tokenizer-invariant
  conceptual space, such that we can transplant a stateful cross-token tokenizer (Factorized BPE
  with <S>/<E>/<CAP> and implicit inter-word spaces) by retraining ONLY the outer
  detokenizer/retokenizer shell?

Modes:
  --mode native      : Evaluate untouched native Qwen2.5-1.5B on exact 2,048-byte windows +
                       40-question World Knowledge MC probe + Case/Boundary consistency.
  --mode transplant  : Replace tokenizer with std_65k / fac_65k / fac_pruned_16k using smart
                       centroid + empirical v_cap warm-start, freeze core according to --shell
                       (emb_only | shell_2_2 | shell_4_2 | full), adapt on matched bytes,
                       and log BPB + World Knowledge recovery curves.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from tokenizer_suite import (
    EOT_ID,
    SYM_CAP,
    SYM_E,
    SYM_S,
    UNICODE_TO_BYTES,
    ArmTokenizer,
    normalize_text,
)

# ---------------------------------------------------------------------------
# 40-Question Tokenizer-Invariant World Knowledge & Reasoning Probe
# Scored by byte-length-normalized exact conditional log-prob:
#   score(opt) = -(NLL(prompt + opt) - NLL(prompt)) / len(opt.encode('utf-8'))
# Random baseline = 25.0%. Tests whether frozen middle layers retain real knowledge!
# ---------------------------------------------------------------------------

WORLD_KNOWLEDGE_MC = [
    # Science & Physics
    ("The chemical symbol for gold is", ["Au", "Ag", "Gd", "Fe"], 0),
    ("Water boils at standard atmospheric pressure at", ["100 degrees Celsius", "50 degrees Celsius", "200 degrees Celsius", "0 degrees Celsius"], 0),
    ("The powerhouse of a eukaryotic cell is the", ["mitochondrion", "ribosome", "lysosome", "Golgi apparatus"], 0),
    ("The planet closest to the Sun is", ["Mercury", "Venus", "Mars", "Jupiter"], 0),
    ("The force that keeps planets in orbit around the Sun is", ["gravity", "magnetism", "friction", "nuclear decay"], 0),
    ("Photosynthesis converts sunlight, water, and carbon dioxide into glucose and", ["oxygen", "nitrogen", "helium", "argon"], 0),
    ("DNA stands for", ["deoxyribonucleic acid", "dinuclear amino acid", "dextrose nitric acid", "diatomic nitrogen acid"], 0),
    ("The speed of light in vacuum is approximately", ["300,000 kilometers per second", "300 kilometers per second", "3,000 meters per second", "30 million meters per hour"], 0),
    ("The atomic number of carbon is", ["6", "12", "8", "14"], 0),
    ("Sound waves cannot travel through", ["a vacuum", "water", "steel", "air"], 0),
    # Geography & History
    ("The capital city of France is", ["Paris", "Lyon", "Berlin", "Madrid"], 0),
    ("The capital city of Japan is", ["Tokyo", "Kyoto", "Seoul", "Beijing"], 0),
    ("The largest ocean on Earth is the", ["Pacific Ocean", "Atlantic Ocean", "Indian Ocean", "Arctic Ocean"], 0),
    ("The Nile River flows primarily through northeastern Africa into the", ["Mediterranean Sea", "Indian Ocean", "Atlantic Ocean", "Baltic Sea"], 0),
    ("Mount Everest is located in the", ["Himalayas", "Andes", "Alps", "Rockies"], 0),
    ("World War II ended in the year", ["1945", "1918", "1939", "1962"], 0),
    ("The first person to walk on the Moon was", ["Neil Armstrong", "Yuri Gagarin", "Isaac Newton", "Galileo Galilei"], 0),
    ("The author of the play Hamlet is", ["William Shakespeare", "Charles Dickens", "Jane Austen", "Mark Twain"], 0),
    ("The Mona Lisa was painted by", ["Leonardo da Vinci", "Pablo Picasso", "Vincent van Gogh", "Claude Monet"], 0),
    ("The ancient pyramids of Giza are located in", ["Egypt", "Greece", "Peru", "India"], 0),
    # Math & Logic
    ("Seven multiplied by eight equals", ["56", "54", "48", "64"], 0),
    ("The square root of 144 is", ["12", "14", "11", "16"], 0),
    ("A triangle has interior angles that sum to", ["180 degrees", "90 degrees", "360 degrees", "270 degrees"], 0),
    ("A prime number is an integer greater than 1 divisible only by 1 and", ["itself", "two", "ten", "zero"], 0),
    ("If all cats are mammals and all mammals are animals, then all cats are", ["animals", "reptiles", "birds", "insects"], 0),
    ("Ten percent of 250 is", ["25", "20", "50", "15"], 0),
    ("The value of pi is approximately", ["3.14159", "2.71828", "1.61803", "4.12345"], 0),
    ("Two raised to the power of ten equals", ["1024", "512", "2048", "100"], 0),
    # Computer Science & Python
    ("In Python, the keyword used to define a function is", ["def", "func", "lambda", "class"], 0),
    ("Binary search on a sorted array of length n runs in time", ["O(log n)", "O(n^2)", "O(2^n)", "O(n!)"], 0),
    ("HTTP status code 404 indicates", ["Not Found", "Internal Server Error", "OK", "Unauthorized"], 0),
    ("In Git, the command to create a local copy of a remote repository is", ["git clone", "git merge", "git rebase", "git stash"], 0),
    ("A stack data structure follows the ordering principle", ["Last-In First-Out", "First-In First-Out", "Random Access", "Priority Only"], 0),
    ("In SQL, the clause used to filter rows before grouping is", ["WHERE", "ORDER BY", "LIMIT", "INSERT"], 0),
    ("One byte consists of", ["8 bits", "4 bits", "16 bits", "32 bits"], 0),
    ("In Python, a dictionary maps unique keys to", ["values", "integers only", "booleans only", "filenames"], 0),
    # Commonsense
    ("If you put ice cubes in a warm glass of water, the ice will", ["melt", "freeze", "explode", "turn into wood"], 0),
    ("To hear music quietly without disturbing others nearby, people wear", ["headphones", "sunglasses", "gloves", "helmets"], 0),
    ("Because it was raining heavily outside, she opened her", ["umbrella", "refrigerator", "suitcase", "oven"], 0),
    ("When the sun sets in the evening, the sky grows", ["dark", "brighter", "frozen", "loud"], 0),
]

CASE_PROBE_WORDS = [
    "algorithm", "mountain", "language", "database", "molecule", "velocity", "calendar",
    "spectrum", "protocol", "membrane", "fraction", "electron", "triangle", "horizon",
    "momentum", "compiler", "gradient", "currency", "symmetry", "bacteria", "theorem",
    "cylinder", "sequence", "catalyst", "artifact", "equation", "diameter", "interval",
    "software", "hardware",
]

CAP_SEED_WORDS = [
    "the", "and", "for", "with", "from", "that", "this", "have", "time", "year",
    "people", "world", "school", "state", "family", "student", "group", "country",
    "problem", "system", "program", "question", "work", "government", "number",
    "night", "point", "home", "water", "room", "mother", "area", "money", "story",
    "fact", "month", "right", "study", "book", "word", "business", "issue", "side",
    "kind", "head", "house", "service", "friend", "father", "power", "hour", "game",
    "line", "member", "law", "city", "community", "name", "president", "team",
    "minute", "idea", "body", "information", "parent", "face", "level", "office",
    "door", "health", "person", "art", "war", "history", "party", "result", "change",
    "morning", "reason", "research", "moment", "air", "teacher", "force", "education",
    "science", "language", "computer", "network", "model", "data", "energy", "market",
    "policy", "theory", "method", "design", "process", "value", "music", "light",
    "earth", "space", "river", "mountain", "ocean", "forest", "winter", "summer",
]


# ---------------------------------------------------------------------------
# Smart Centroid + Empirical v_cap Embedding Warm-Start Initialization
# ---------------------------------------------------------------------------

def _decode_bpe_bytes(sym_str: str) -> bytes:
    return bytes(UNICODE_TO_BYTES[c] for c in sym_str if c in UNICODE_TO_BYTES)


def init_transplanted_embeddings(
    model: AutoModelForCausalLM,
    qwen_tok: AutoTokenizer,
    target_arm: ArmTokenizer,
) -> dict[str, int | float]:
    """
    Initialize target tokenizer embeddings from Qwen's native embedding matrix:
      - std_65k: exact 1-to-1 copy when single Qwen token, else mean of Qwen subword embeddings.
      - fac_65k / fac_pruned_16k:
          * <S>word<E>      -> centroid of Qwen('word') and Qwen(' word')
          * <CAP><S>word<E> -> centroid of Qwen('Word') and Qwen(' Word')
          * <CAP>           -> empirical capitalization direction mean(E(' Word') - E(' word'))
          * prefixes/affixes/punct/non-ASCII -> mean of Qwen subword embeddings.
    """
    orig_emb = model.get_input_embeddings().weight.detach().float().cpu()
    tied = bool(getattr(model.config, "tie_word_embeddings", True))
    orig_out = None if tied else model.get_output_embeddings().weight.detach().float().cpu()

    d_model = orig_emb.shape[1]
    mean_emb = orig_emb.mean(dim=0)
    mean_norm = orig_emb.norm(dim=-1).mean().item()
    mean_out = None if tied else orig_out.mean(dim=0)

    def embed_text(E: torch.Tensor, fallback: torch.Tensor, s: str) -> tuple[torch.Tensor, bool]:
        if not s:
            return fallback.clone(), False
        q_ids = qwen_tok.encode(s, add_special_tokens=False)
        if not q_ids:
            return fallback.clone(), False
        return E[q_ids].mean(dim=0), (len(q_ids) == 1)

    # Estimate empirical capitalization direction v_cap in Qwen's native space
    def compute_v_cap(E: torch.Tensor) -> torch.Tensor:
        diffs = []
        for w in CAP_SEED_WORDS:
            low_ids = qwen_tok.encode(" " + w, add_special_tokens=False)
            cap_ids = qwen_tok.encode(" " + w[0].upper() + w[1:], add_special_tokens=False)
            if len(low_ids) == 1 and len(cap_ids) == 1:
                diffs.append(E[cap_ids[0]] - E[low_ids[0]])
        if not diffs:
            return torch.zeros(d_model)
        v = torch.stack(diffs).mean(dim=0)
        # Scale to ~0.5x mean embedding norm so it is a strong clean direction without exploding logits
        v = v / (v.norm() + 1e-8) * (0.5 * E.norm(dim=-1).mean())
        return v

    v_cap_in = compute_v_cap(orig_emb)
    v_cap_out = None if tied else compute_v_cap(orig_out)

    new_V = target_arm.vocab_size
    new_in = torch.empty((new_V, d_model), dtype=torch.float32)
    new_out = None if tied else torch.empty((new_V, d_model), dtype=torch.float32)

    qwen_eos = qwen_tok.eos_token_id if qwen_tok.eos_token_id is not None else 0
    exact_hits = 0
    fallback_hits = 0

    def fill_row(tid: int, E: torch.Tensor, fb: torch.Tensor, v_cap: torch.Tensor) -> tuple[torch.Tensor, bool, bool]:
        if tid == EOT_ID:
            return E[qwen_eos].clone(), True, False
        tok_str = target_arm.backend.id_to_token(tid)
        if tok_str is None:
            return fb.clone(), False, True

        if target_arm.kind == "standard":
            raw = _decode_bpe_bytes(tok_str)
            try:
                s = raw.decode("utf-8")
            except UnicodeDecodeError:
                return fb.clone(), False, True
            vec, exact = embed_text(E, fb, s)
            return vec, exact, False

        # Factorized BPE token
        has_cap = SYM_CAP in tok_str
        has_s = SYM_S in tok_str
        has_e = SYM_E in tok_str
        core = tok_str.replace(SYM_CAP, "").replace(SYM_S, "").replace(SYM_E, "")

        if not core:
            # Pure control marker: <CAP>, <S>, <E>, <CAP><S>
            if has_cap:
                return v_cap.clone(), False, False
            return fb.clone(), False, True

        raw = _decode_bpe_bytes(core)
        try:
            s = raw.decode("utf-8")
        except UnicodeDecodeError:
            return fb.clone(), False, True

        if has_cap and s:
            s_cap = s[0].upper() + s[1:]
            v1, e1 = embed_text(E, fb, s_cap)
            v2, e2 = embed_text(E, fb, " " + s_cap)
            return 0.5 * (v1 + v2), (e1 or e2), False

        if has_s:
            # Word-initial (<S>word<E> or <S>prefix): centroid of bare + space-prefixed form!
            v1, e1 = embed_text(E, fb, s)
            v2, e2 = embed_text(E, fb, " " + s)
            return 0.5 * (v1 + v2), (e1 or e2), False

        vec, exact = embed_text(E, fb, s)
        return vec, exact, False

    for tid in range(new_V):
        v, ex, fb_flag = fill_row(tid, orig_emb, mean_emb, v_cap_in)
        new_in[tid] = v
        if ex:
            exact_hits += 1
        if fb_flag:
            fallback_hits += 1
        if not tied:
            vo, _, _ = fill_row(tid, orig_out, mean_out, v_cap_out)
            new_out[tid] = vo

    # Resize model embeddings cleanly and copy initialized weights
    model.resize_token_embeddings(new_V)
    with torch.no_grad():
        in_w = model.get_input_embeddings().weight
        in_w.copy_(new_in.to(dtype=in_w.dtype, device=in_w.device))
        if not tied:
            out_w = model.get_output_embeddings().weight
            out_w.copy_(new_out.to(dtype=out_w.dtype, device=out_w.device))
        else:
            model.tie_weights()

    return {
        "new_vocab": new_V,
        "tied_embeddings": tied,
        "exact_1tok_copies": exact_hits,
        "fallback_rows": fallback_hits,
        "mean_emb_norm": round(mean_norm, 4),
    }


def apply_shell_freeze(model: AutoModelForCausalLM, shell: str) -> dict[str, int | float]:
    """
    Freeze core Transformer layers while unfreezing only the designated detokenizer/retokenizer shell:
      - emb_only  : embeddings (+ lm_head + final norm) only; 100% of Transformer layers frozen
      - shell_2_2 : embeddings + layers[0:2] + layers[-2:] + final norm
      - shell_4_2 : embeddings + layers[0:4] + layers[-2:] + final norm
      - full      : all parameters unfrozen
    """
    layers = model.model.layers
    n_layers = len(layers)

    for p in model.parameters():
        p.requires_grad = False

    # Always unfreeze input embeddings, output head (if untied), and final RMSNorm
    for p in model.get_input_embeddings().parameters():
        p.requires_grad = True
    for p in model.get_output_embeddings().parameters():
        p.requires_grad = True
    for p in model.model.norm.parameters():
        p.requires_grad = True

    unfrozen_indices: list[int] = []
    if shell == "emb_only":
        unfrozen_indices = []
    elif shell == "shell_2_2":
        unfrozen_indices = [0, 1, n_layers - 2, n_layers - 1]
    elif shell == "shell_4_2":
        unfrozen_indices = [0, 1, 2, 3, n_layers - 2, n_layers - 1]
    elif shell == "full":
        unfrozen_indices = list(range(n_layers))
    else:
        raise ValueError(f"Unknown shell: {shell}")

    for idx in unfrozen_indices:
        for p in layers[idx].parameters():
            p.requires_grad = True

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "n_layers_total": n_layers,
        "n_layers_unfrozen": len(unfrozen_indices),
        "unfrozen_layer_indices": unfrozen_indices,
        "frozen_layer_pct": round(100.0 * (1.0 - len(unfrozen_indices) / n_layers), 2),
        "total_params": total_p,
        "trainable_params": train_p,
        "trainable_param_pct": round(100.0 * train_p / total_p, 2),
    }


# ---------------------------------------------------------------------------
# Exact Lossless BPB, World Knowledge MC, and Case Spread Evaluators
# ---------------------------------------------------------------------------

def _encode_fn_for(tok_obj):
    if isinstance(tok_obj, ArmTokenizer):
        return (lambda s: tok_obj.encode(s, already_normalized=True)), tok_obj.eot_id
    eos = tok_obj.eos_token_id if tok_obj.eos_token_id is not None else 0
    return (lambda s: tok_obj.encode(s, add_special_tokens=False)), eos


@torch.no_grad()
def evaluate_bpb_on_raw_val(
    model: AutoModelForCausalLM,
    val_dir: Path,
    tok_obj,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    max_eval_ctx: int = 1024,
    max_windows_per_dom: int | None = None,
) -> dict[str, float]:
    """Evaluate exact lossless BPB on the IDENTICAL raw 2,048-byte validation windows."""
    model.eval()
    encode_fn, bos_id = _encode_fn_for(tok_obj)
    results: dict[str, float] = {}
    tot_nll_all = 0.0
    tot_bytes_all = 0

    for dom in ("english", "code", "multilingual"):
        # Load pre-encoded ids if available for ArmTokenizer, else encode raw_dom.jsonl live
        pre_path = (val_dir / f"{tok_obj.name}_{dom}.json") if isinstance(tok_obj, ArmTokenizer) else None
        if pre_path is not None and pre_path.exists():
            windows = json.loads(pre_path.read_text())
        else:
            raw_items = [json.loads(l) for l in (val_dir / f"raw_{dom}.jsonl").read_text().splitlines() if l.strip()]
            windows = [{"utf8_bytes": x["utf8_bytes"], "ids": encode_fn(x["text"])} for x in raw_items]

        if max_windows_per_dom is not None:
            windows = windows[:max_windows_per_dom]

        dom_nll = 0.0
        dom_bytes = 0
        dom_toks = 0

        short_seqs: list[list[int]] = []
        long_seqs: list[list[int]] = []
        for w in windows:
            ids = w["ids"]
            if not ids:
                continue
            dom_bytes += int(w["utf8_bytes"])
            dom_toks += len(ids)
            seq = [bos_id] + ids
            if len(ids) <= max_eval_ctx:
                short_seqs.append(seq)
            else:
                long_seqs.append(seq)

        short_seqs.sort(key=len)
        EVAL_BS = 16
        for bi in range(0, len(short_seqs), EVAL_BS):
            batch = short_seqs[bi : bi + EVAL_BS]
            max_len = max(len(s) - 1 for s in batch)
            bs = len(batch)
            x = torch.full((bs, max_len), bos_id, dtype=torch.long, device=device)
            y = torch.full((bs, max_len), -100, dtype=torch.long, device=device)
            for row_i, s in enumerate(batch):
                L = len(s) - 1
                x[row_i, :L] = torch.tensor(s[:-1], dtype=torch.long, device=device)
                y[row_i, :L] = torch.tensor(s[1:], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(input_ids=x, use_cache=False).logits
                loss_sum = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100, reduction="sum")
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
                off = scored - start
                x = torch.tensor(sub_x, dtype=torch.long, device=device).unsqueeze(0)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    logits = model(input_ids=x, use_cache=False).logits
                y_sl = torch.tensor(sub_y[off:], dtype=torch.long, device=device)
                dom_nll += float(F.cross_entropy(logits[0, off:, :].float(), y_sl, reduction="sum").item())
                scored = end

        bpb = dom_nll / (dom_bytes * math.log(2.0))
        results[f"bpb_{dom}"] = round(bpb, 5)
        results[f"tok_per_byte_{dom}"] = round(dom_toks / max(dom_bytes, 1), 4)
        tot_nll_all += dom_nll
        tot_bytes_all += dom_bytes

    results["bpb_overall"] = round(tot_nll_all / (tot_bytes_all * math.log(2.0)), 5)
    results["bpb_weighted"] = round(
        0.70 * results["bpb_english"] + 0.25 * results["bpb_code"] + 0.05 * results["bpb_multilingual"],
        5,
    )
    model.train()
    return results


@torch.no_grad()
def _span_nll(model, tok_obj, prefix: str, target: str, device: torch.device, amp_dtype) -> tuple[float, int]:
    encode_fn, bos_id = _encode_fn_for(tok_obj)
    p_norm = normalize_text(prefix)
    full_norm = normalize_text(prefix + target)
    tgt_bytes = len(full_norm.encode("utf-8")) - len(p_norm.encode("utf-8"))

    def tot_nll(s: str) -> float:
        if not s:
            return 0.0
        ids = encode_fn(s)
        if not ids:
            return 0.0
        seq = [bos_id] + ids
        x = torch.tensor(seq[:-1], dtype=torch.long, device=device).unsqueeze(0)
        y = torch.tensor(seq[1:], dtype=torch.long, device=device).unsqueeze(0)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(input_ids=x, use_cache=False).logits
            return float(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum").item())

    return tot_nll(full_norm) - tot_nll(p_norm), max(tgt_bytes, 1)


@torch.no_grad()
def evaluate_probes(model, tok_obj, device: torch.device, amp_dtype) -> dict[str, float]:
    """Tokenizer-invariant 40-question World Knowledge MC accuracy + Case/Boundary Spread."""
    model.eval()

    # 1. World Knowledge MC (exact byte-normalized conditional NLL)
    correct = 0
    gold_bpbs = []
    margins = []
    for prompt, options, gold_idx in WORLD_KNOWLEDGE_MC:
        opt_bpbs = []
        for opt in options:
            nll, nb = _span_nll(model, tok_obj, prompt, " " + opt, device, amp_dtype)
            opt_bpbs.append(nll / (nb * math.log(2.0)))
        pred = int(np.argmin(opt_bpbs))
        if pred == gold_idx:
            correct += 1
        gold_bpb = opt_bpbs[gold_idx]
        best_wrong = min(b for i, b in enumerate(opt_bpbs) if i != gold_idx)
        gold_bpbs.append(gold_bpb)
        margins.append(best_wrong - gold_bpb)  # positive = confident correct margin

    # 2. Case & Boundary Consistency Spread
    spreads = []
    for w in CASE_PROBE_WORDS:
        W = w[0].upper() + w[1:]
        bpbs = []
        for pre, tgt in (("The concept of ", w), ("", W), ("Topic: ", w), ("Example (", w)):
            nll, nb = _span_nll(model, tok_obj, pre, tgt, device, amp_dtype)
            bpbs.append(nll / (nb * math.log(2.0)))
        spreads.append(max(bpbs) - min(bpbs))

    model.train()
    return {
        "wk_mc_acc": round(100.0 * correct / len(WORLD_KNOWLEDGE_MC), 2),
        "wk_mc_correct": correct,
        "wk_mc_total": len(WORLD_KNOWLEDGE_MC),
        "wk_gold_bpb": round(float(np.mean(gold_bpbs)), 4),
        "wk_margin_bpb": round(float(np.mean(margins)), 4),
        "case_spread_bpb": round(float(np.mean(spreads)), 4),
    }


# ---------------------------------------------------------------------------
# Fast RAM-Mapped Token Loader
# ---------------------------------------------------------------------------

class FastShardLoader:
    def __init__(self, bin_path: Path, seq_len: int, batch_size: int, seed: int = 1337):
        self.data = np.fromfile(bin_path, dtype=np.uint16)  # Load entire ~150MB shard straight into RAM!
        self.n_tokens = len(self.data)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.n_chunks = (self.n_tokens - 1) // seq_len
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(self.n_chunks, dtype=np.int64)
        self.rng.shuffle(self.order)
        self.cursor = 0

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        xs = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        for b in range(self.batch_size):
            if self.cursor >= self.n_chunks:
                self.rng.shuffle(self.order)
                self.cursor = 0
            s = int(self.order[self.cursor]) * self.seq_len
            self.cursor += 1
            ch = self.data[s : s + self.seq_len + 1].astype(np.int64)
            xs[b] = ch[:-1]
            ys[b] = ch[1:]
        return (
            torch.from_numpy(xs).to(device, non_blocking=True),
            torch.from_numpy(ys).to(device, non_blocking=True),
        )


def wsd_lr(step: int, total_steps: int, max_lr: float, warmup: int) -> float:
    min_lr = max_lr * 0.1
    if step < warmup:
        return max_lr * (step + 1) / max(warmup, 1)
    decay = max(1, int(0.15 * total_steps))
    if step < total_steps - decay:
        return max_lr
    prog = (step - (total_steps - decay)) / decay
    return max_lr + (min_lr - max_lr) * prog


def select_device(req: str) -> tuple[torch.device, torch.dtype | None]:
    if req == "auto":
        if torch.cuda.is_available():
            req = "cuda"
        elif torch.backends.mps.is_available():
            req = "mps"
        else:
            req = "cpu"
    dev = torch.device(req)
    if dev.type == "cuda":
        return dev, (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    return dev, None


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("native", "transplant"), required=True)
    p.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--arm", choices=("std_65k", "fac_65k", "fac_pruned_16k"), default="fac_65k")
    p.add_argument("--shell", choices=("emb_only", "shell_2_2", "shell_4_2", "full"), default="shell_2_2")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--micro-batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr-emb", type=float, default=5e-4)
    p.add_argument("--lr-shell", type=float, default=2e-4)
    p.add_argument("--target-bytes", type=int, default=240_000_000)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--max-val-windows", type=int, default=None)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device, amp_dtype = select_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading pretrained model [{args.model_id}] on {device} (amp={amp_dtype})...")
    load_dtype = amp_dtype if amp_dtype is not None else torch.float32
    qwen_tok = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=load_dtype,
        attn_implementation="sdpa",
    ).to(device)

    if args.mode == "native":
        t0 = time.time()
        bpb = evaluate_bpb_on_raw_val(
            model, data_dir / "val", qwen_tok, device, amp_dtype,
            max_eval_ctx=args.seq_len, max_windows_per_dom=args.max_val_windows,
        )
        probes = evaluate_probes(model, qwen_tok, device, amp_dtype)
        res = {
            "mode": "native",
            "model_id": args.model_id,
            "vocab_size": len(qwen_tok),
            "wall_sec": round(time.time() - t0, 2),
            **bpb,
            **probes,
        }
        (out_dir / "native_baseline.json").write_text(json.dumps(res, indent=2))
        print(f"=== Native [{args.model_id}] Baseline ({res['wall_sec']}s) ===")
        print(f"  BPB   : weighted={bpb['bpb_weighted']:.4f} (eng={bpb['bpb_english']:.4f}, code={bpb['bpb_code']:.4f}, multi={bpb['bpb_multilingual']:.4f})")
        print(f"  Probes: WK_MC={probes['wk_mc_acc']:.1f}% ({probes['wk_mc_correct']}/{probes['wk_mc_total']}), margin={probes['wk_margin_bpb']:+.4f}, case_spread={probes['case_spread_bpb']:.4f}")
        return

    # Transplant mode
    meta = json.loads((data_dir / "dataset_meta.json").read_text())
    arm_info = meta["train_arms"][args.arm]
    arm_tok = ArmTokenizer.load(data_dir / "tokenizers", args.arm)

    print(f"Initializing [{args.arm}] embeddings via Qwen centroid + v_cap warm start...")
    init_stats = init_transplanted_embeddings(model, qwen_tok, arm_tok)
    print(f"  Init stats: {init_stats}")

    freeze_stats = apply_shell_freeze(model, args.shell)
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    print(f"  Shell [{args.shell}]: unfrozen {freeze_stats['n_layers_unfrozen']}/{freeze_stats['n_layers_total']} layers "
          f"({freeze_stats['frozen_layer_pct']}% frozen) | trainable={freeze_stats['trainable_params']/1e6:.1f}M ({freeze_stats['trainable_param_pct']}%)")

    loader = FastShardLoader(data_dir / "train" / f"{args.arm}.bin", args.seq_len, args.micro_batch_size, seed=args.seed)
    bytes_per_tok = float(arm_info["bytes_per_token"])
    toks_per_step = args.micro_batch_size * args.grad_accum * args.seq_len
    bytes_per_step = toks_per_step * bytes_per_tok

    total_steps = args.max_steps if args.max_steps is not None else max(1, int(math.ceil(args.target_bytes / bytes_per_step)))
    warmup_steps = min(60, max(1, total_steps // 15))
    eval_every = args.eval_every if args.eval_every is not None else max(1, total_steps // 6)

    # Parameter groups: higher LR on new embeddings, gentler LR on pretrained shell layers
    emb_param_ids = {id(p) for p in model.get_input_embeddings().parameters()} | {id(p) for p in model.get_output_embeddings().parameters()}
    emb_params = [p for p in model.parameters() if p.requires_grad and id(p) in emb_param_ids]
    shell_decay = [p for p in model.parameters() if p.requires_grad and id(p) not in emb_param_ids and p.ndim >= 2]
    shell_nodecay = [p for p in model.parameters() if p.requires_grad and id(p) not in emb_param_ids and p.ndim < 2]

    param_groups = [{"params": emb_params, "lr": args.lr_emb, "weight_decay": 0.0, "base_lr": args.lr_emb}]
    if shell_decay:
        param_groups.append({"params": shell_decay, "lr": args.lr_shell, "weight_decay": 0.05, "base_lr": args.lr_shell})
    if shell_nodecay:
        param_groups.append({"params": shell_nodecay, "lr": args.lr_shell, "weight_decay": 0.0, "base_lr": args.lr_shell})

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=(device.type == "cuda"))

    cfg = {
        "model_id": args.model_id,
        "arm": args.arm,
        "shell": args.shell,
        "init_stats": init_stats,
        "freeze_stats": freeze_stats,
        "seq_len": args.seq_len,
        "tokens_per_step": toks_per_step,
        "bytes_per_token": bytes_per_tok,
        "total_steps": total_steps,
        "planned_tokens": total_steps * toks_per_step,
        "planned_bytes": int(total_steps * bytes_per_step),
        "lr_emb": args.lr_emb,
        "lr_shell": args.lr_shell,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    print(f"=== Transplant [{args.arm} | {args.shell}] Budget: {total_steps} steps x {toks_per_step:,} tok = {total_steps*toks_per_step/1e6:.1f}M tok ({total_steps*bytes_per_step/1e6:.1f} MB) ===")

    # Use bf16 forward + compile if CUDA
    train_model = torch.compile(model) if (args.compile and device.type == "cuda") else model

    log_f = (out_dir / "metrics.jsonl").open("w", encoding="utf-8")
    t0 = time.time()

    def do_eval(step: int, train_loss: float | None, run_probes: bool = False) -> dict:
        bpb = evaluate_bpb_on_raw_val(
            model, data_dir / "val", arm_tok, device, amp_dtype,
            max_eval_ctx=args.seq_len, max_windows_per_dom=args.max_val_windows,
        )
        pr = evaluate_probes(model, arm_tok, device, amp_dtype) if run_probes else {}
        toks_seen = step * toks_per_step
        bytes_seen = int(round(toks_seen * bytes_per_tok))
        rec = {
            "step": step,
            "tokens_seen": toks_seen,
            "bytes_seen": bytes_seen,
            "wall_sec": round(time.time() - t0, 2),
            "train_loss_tok": round(train_loss, 5) if train_loss is not None else None,
            **bpb,
            **pr,
        }
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        pr_str = f" | WK={pr['wk_mc_acc']:.1f}% spread={pr['case_spread_bpb']:.3f}" if pr else ""
        print(
            f"  [step {step:4d}/{total_steps}] bytes={bytes_seen/1e6:5.1f}MB tok={toks_seen/1e6:5.1f}M | "
            f"BPB(all={bpb['bpb_weighted']:.4f}, eng={bpb['bpb_english']:.4f}, "
            f"code={bpb['bpb_code']:.4f}, multi={bpb['bpb_multilingual']:.4f}){pr_str} | {rec['wall_sec']:5.1f}s"
        )
        return rec

    # Step 0: pure zero-shot warm-start eval (with World Knowledge probe!)
    do_eval(0, None, run_probes=True)

    run_loss = 0.0
    loss_n = 0
    for step in range(1, total_steps + 1):
        for pg in optimizer.param_groups:
            pg["lr"] = wsd_lr(step - 1, total_steps, pg["base_lr"], warmup_steps)

        optimizer.zero_grad(set_to_none=True)
        sl = 0.0
        for _ in range(args.grad_accum):
            x, y = loader.next_batch(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = train_model(input_ids=x, use_cache=False).logits
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)) / args.grad_accum
            loss.backward()
            sl += float(loss.item())
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()

        run_loss += sl
        loss_n += 1
        if step % eval_every == 0 or step == total_steps:
            avg_l = run_loss / max(loss_n, 1)
            run_loss, loss_n = 0.0, 0
            do_eval(step, avg_l, run_probes=(step == total_steps))

    log_f.close()
    print(f"=== Finished [{args.arm} | {args.shell}] in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
