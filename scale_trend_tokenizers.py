"""
Clean-Room 4-Arm Tokenizer Suite for the 3-Scale Trend Study (all V = 65,536, 100% UTF-8 lossless).

Fixes every blemish uncovered in our 50M pilot & live Claude API verification:
  - Full binary operator spacing set (matches real Claude: =, ==, !=, <, >, <=, >=, +=, -=, &&, ||, =>, ->, etc.)
  - Introduces Arm 3 (`fac_w_only`): Single-Marker <W> Free-Space BPE — unifies "apple" and " apple"
    identically to Claude's <S>..<E>, while ELIMINATING <E> suffix fragmentation on camelCase code!

Arms:
  0. std_gpt4   : Standard GPT-4 / cl100k byte-level BPE (glues punct & punct+\n onto letters)
  1. std_clean  : Trick 1 ONLY — clean non-gluing regex + full symmetric op spacing (100% static BPE)
  2. fac_nocap  : Trick 1 + Trick 2 — Claude-style <S>word<E> wrappers + implicit inter-word spaces
  3. fac_w_only : Trick 1 + Single-Marker <W> — <W>word prefix ONLY (zero <E> suffix fragmentation!)
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from tokenizer_suite import (
    BASE_256_ALPHABET,
    EOT_ID,
    SPECIAL_EOT,
    STANDARD_BPE_PATTERN,
    STRESS_STRINGS,
    SYM_E,
    SYM_S,
    _FACTORIZED_CHUNK_RE,
    _is_ascii_punct_chunk,
    _is_wrapped_letter_cp,
    byte_decode_str,
    byte_encode_str,
    defactorize_symbols,
    normalize_text,
)

TREND_ARMS = ("std_gpt4", "std_o200k", "std_clean", "fac_nocap", "fac_w_only")

# Exact OpenAI o200k_base (GPT-4o / o1 / o3) pre-tokenization pattern from tiktoken
O200K_BPE_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# Single-marker word-start symbol (PUA codepoint, strictly outside 256 byte-mapped symbols)
SYM_W = "\ue004"

# Full symmetric-space binary operator set (verified against live Claude 4.6 & 4.7 API!)
FULL_SYMMETRIC_OPS = frozenset({
    "=", "==", "===", "!=", "!==",
    "+", "-", "*", "/", "%", "**",
    "<", ">", "<=", ">=", "<<", ">>",
    "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
    "&&", "||", "&", "|", "^",
    "=>", "->", ":=", "::", ":", "?", "??",
})


def _is_unicode_letter(ch: str) -> bool:
    return _is_wrapped_letter_cp(ord(ch))


def _clean_chunks(text: str) -> list[tuple[str, str]]:
    if not text:
        return []
    return [(m.lastgroup, m.group(0)) for m in _FACTORIZED_CHUNK_RE.finditer(text)]


def _merge_punct_spaces_static(raw_chunks: list[tuple[str, str]]) -> list[str]:
    """Arm 1 (std_clean): Static byte-level BPE with clean un-glued punct and full binary op spacing."""
    out: list[str] = []
    i = 0
    n = len(raw_chunks)
    while i < n:
        kind, txt = raw_chunks[i]
        if kind == "WS" and txt == " " and i + 1 < n and raw_chunks[i + 1][0] == "W":
            out.append(byte_encode_str(" " + raw_chunks[i + 1][1]))
            i += 2
            continue
        if kind == "WS" and txt == " " and i + 1 < n and _is_ascii_punct_chunk(raw_chunks[i + 1][0], raw_chunks[i + 1][1]):
            p_txt = raw_chunks[i + 1][1]
            if p_txt in FULL_SYMMETRIC_OPS and i + 2 < n and raw_chunks[i + 2] == ("WS", " "):
                out.append(byte_encode_str(" " + p_txt + " "))
                i += 3
                continue
            out.append(byte_encode_str(" " + p_txt))
            i += 2
            continue
        if _is_ascii_punct_chunk(kind, txt) and i + 1 < n and raw_chunks[i + 1] == ("WS", " "):
            out.append(byte_encode_str(txt + " "))
            i += 2
            continue
        out.append(byte_encode_str(txt))
        i += 1
    return out


def _merge_factorized_chunks(raw_chunks: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Shared free-space chunk stream for Arm 2 (fac_nocap) and Arm 3 (fac_w_only)."""
    merged: list[tuple[str, str]] = []
    i = 0
    n = len(raw_chunks)
    while i < n:
        kind, txt = raw_chunks[i]
        # Free inter-word space strictly between two word chunks
        if (
            kind == "WS"
            and txt == " "
            and merged
            and merged[-1][0] == "W"
            and i + 1 < n
            and raw_chunks[i + 1][0] == "W"
        ):
            i += 1
            continue
        if kind == "WS" and txt == " " and i + 1 < n and _is_ascii_punct_chunk(raw_chunks[i + 1][0], raw_chunks[i + 1][1]):
            p_txt = raw_chunks[i + 1][1]
            if p_txt in FULL_SYMMETRIC_OPS and i + 2 < n and raw_chunks[i + 2] == ("WS", " "):
                merged.append(("P", " " + p_txt + " "))
                i += 3
                continue
            merged.append(("P", " " + p_txt))
            i += 2
            continue
        if _is_ascii_punct_chunk(kind, txt) and i + 1 < n and raw_chunks[i + 1] == ("WS", " "):
            merged.append(("P", txt + " "))
            i += 2
            continue
        merged.append((kind, txt))
        i += 1
    return merged


def transform_all_three_trend(text: str) -> tuple[str, str, str]:
    """Single-pass regex computing pre-tokenized strings for std_clean, fac_nocap, fac_w_only."""
    if not text:
        return "", "", ""
    raw_chunks = _clean_chunks(text)
    c1 = _merge_punct_spaces_static(raw_chunks)
    merged = _merge_factorized_chunks(raw_chunks)

    c2: list[str] = []
    c3: list[str] = []
    for kind, txt in merged:
        b = byte_encode_str(txt)
        if kind == "W":
            c2.append(SYM_S + b + SYM_E)
            c3.append(SYM_W + b)
        else:
            c2.append(b)
            c3.append(b)
    return " ".join(c1), " ".join(c2), " ".join(c3)


def transform_for_trend_arm(arm_name: str, text: str) -> str:
    if arm_name in ("std_gpt4", "std_o200k"):
        return text
    raw_chunks = _clean_chunks(text)
    if arm_name == "std_clean":
        return " ".join(_merge_punct_spaces_static(raw_chunks))
    merged = _merge_factorized_chunks(raw_chunks)
    if arm_name == "fac_nocap":
        return " ".join((SYM_S + byte_encode_str(t) + SYM_E) if k == "W" else byte_encode_str(t) for k, t in merged)
    if arm_name == "fac_w_only":
        return " ".join((SYM_W + byte_encode_str(t)) if k == "W" else byte_encode_str(t) for k, t in merged)
    raise ValueError(f"Unknown arm: {arm_name}")


def decode_w_only_symbols(sym_stream: str) -> str:
    """
    Exact 100% lossless decoder for Single-Marker <W> Free-Space BPE (`fac_w_only`).

    Because maximal runs of Unicode letters (\\p{L}+) can never be directly adjacent without a
    non-letter separator, whenever a <W> word-start marker appears immediately after a decoded
    Unicode letter, an elided single ASCII space ' ' is restored deterministically.
    """
    if not sym_stream:
        return ""
    out: list[str] = []
    buf: list[str] = []

    def flush_buf() -> None:
        if buf:
            out.append(byte_decode_str("".join(buf)))
            buf.clear()

    for ch in sym_stream:
        if ch == SYM_W:
            flush_buf()
            if out and out[-1] and _is_unicode_letter(out[-1][-1]):
                out.append(" ")
        else:
            buf.append(ch)
    flush_buf()
    return "".join(out)


@dataclass
class TrendTokenizer:
    name: str
    backend: Tokenizer

    @property
    def vocab_size(self) -> int:
        return self.backend.get_vocab_size()

    @property
    def eot_id(self) -> int:
        tid = self.backend.token_to_id(SPECIAL_EOT)
        assert tid is not None
        return tid

    def encode(self, text: str, already_normalized: bool = False) -> list[int]:
        if not already_normalized:
            text = normalize_text(text)
        if not text:
            return []
        s = transform_for_trend_arm(self.name, text)
        return self.backend.encode(s, add_special_tokens=False).ids

    def encode_batch(
        self,
        texts: Sequence[str],
        already_normalized: bool = False,
        pre_transformed: Sequence[str] | None = None,
    ) -> list[list[int]]:
        if pre_transformed is not None:
            return [enc.ids for enc in self.backend.encode_batch(list(pre_transformed), add_special_tokens=False)]
        if not already_normalized:
            texts = [normalize_text(t) for t in texts]
        if self.name in ("std_gpt4", "std_o200k"):
            return [enc.ids for enc in self.backend.encode_batch(list(texts), add_special_tokens=False)]
        tr = [transform_for_trend_arm(self.name, t) for t in texts]
        return [enc.ids for enc in self.backend.encode_batch(tr, add_special_tokens=False)]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        if self.name in ("std_gpt4", "std_o200k"):
            return self.backend.decode(list(ids), skip_special_tokens=skip_special_tokens)
        eot = self.eot_id
        pieces = []
        for tid in ids:
            if skip_special_tokens and tid == eot:
                continue
            tok = self.backend.id_to_token(int(tid))
            if tok is not None:
                pieces.append(tok)
        sym_stream = "".join(pieces)
        if self.name == "std_clean":
            return byte_decode_str(sym_stream)
        if self.name == "fac_nocap":
            return defactorize_symbols(sym_stream)
        if self.name == "fac_w_only":
            return decode_w_only_symbols(sym_stream)
        raise ValueError(self.name)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.backend.save(str(directory / f"{self.name}.json"))
        (directory / f"{self.name}.meta.json").write_text(
            json.dumps({"name": self.name, "vocab_size": self.vocab_size, "eot_id": self.eot_id}, indent=2)
        )

    @classmethod
    def load(cls, directory: Path, name: str) -> "TrendTokenizer":
        backend = Tokenizer.from_file(str(directory / f"{name}.json"))
        return cls(name=name, backend=backend)


def train_trend_arm(
    arm_name: str,
    texts: Iterable[str],
    vocab_size: int = 65536,
    min_frequency: int = 2,
) -> TrendTokenizer:
    tok = Tokenizer(models.BPE())
    if arm_name in ("std_gpt4", "std_o200k"):
        pat = STANDARD_BPE_PATTERN if arm_name == "std_gpt4" else O200K_BPE_PATTERN
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(pattern=Regex(pat), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ])
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=[SPECIAL_EOT],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator(texts, trainer=trainer)
    else:
        tok.pre_tokenizer = pre_tokenizers.Split(pattern=" ", behavior="removed")
        if arm_name == "std_clean":
            alpha = BASE_256_ALPHABET
        elif arm_name == "fac_nocap":
            alpha = BASE_256_ALPHABET + [SYM_S, SYM_E]
        elif arm_name == "fac_w_only":
            alpha = BASE_256_ALPHABET + [SYM_W]
        else:
            raise ValueError(arm_name)
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=[SPECIAL_EOT],
            initial_alphabet=alpha,
            show_progress=False,
        )

        def _iter() -> Iterable[str]:
            for doc in texts:
                s = transform_for_trend_arm(arm_name, doc)
                if s:
                    yield s

        tok.train_from_iterator(_iter(), trainer=trainer)
    return TrendTokenizer(name=arm_name, backend=tok)


EXTRA_TESTS = [
    "for (int i = 0; i < n; i++) {\n    total_sum += arr[i].value;\n    if (a <= b && c >= d) x => y;\n}\n",
    "const userProfile = await fetchUser(user_id); const ProfileManager = myProfilePage;\n",
    "fn main() -> Result<(), Box<dyn Error>> { let v: Vec<String> = vec![]; Ok(()) }\n",
    "日本語のテスト apple banana  two spaces\t\ttabbed   (apple) _apple .apple 0apple0 apple0 0 apple",
    "café naïve résumé Москва القاهرة हिन्दी 🚀👨‍👩‍👧‍👦 a\u0301",
]


def run_self_test() -> None:
    all_tests = [normalize_text(s) for s in (STRESS_STRINGS + EXTRA_TESTS)]
    corpus = all_tests * 30
    print(f"Testing 4-arm clean trend tokenizers on {len(all_tests)} stress strings...")
    for s in all_tests:
        a, b, c = transform_all_three_trend(s)
        assert a == transform_for_trend_arm("std_clean", s)
        assert b == transform_for_trend_arm("fac_nocap", s)
        assert c == transform_for_trend_arm("fac_w_only", s)
    print("  Bit-for-bit fast transform match: PASS")

    trained = {}
    for name in TREND_ARMS:
        arm = train_trend_arm(name, corpus, vocab_size=650)
        trained[name] = arm
        for s in all_tests:
            ids = arm.encode(s, already_normalized=True)
            rt = arm.decode(ids)
            assert rt == s, f"[{name}] Roundtrip failed!\n  in : {s!r}\n  out: {rt!r}"
        print(f"  PASS [{name:10s}] V={arm.vocab_size:4d} eot={arm.eot_id}")

    # Verify camelCase & operator fixes directly!
    s_ops = "for (int i = 0; i < n; i++) total_sum += arr[i];"
    s_cam = "userProfile myProfilePage ProfileManager"
    for label, s in [("OPS", s_ops), ("CAMEL", s_cam)]:
        print(f"\n  [{label}] {s!r}")
        for name in TREND_ARMS:
            t = trained[name]
            ids = t.encode(s)
            pcs = []
            for i in ids:
                raw = t.backend.id_to_token(i)
                if name in ("std_gpt4", "std_o200k"):
                    pcs.append(t.backend.decode([i]))
                else:
                    pcs.append("".join(
                        "<S>" if c == SYM_S else ("<E>" if c == SYM_E else ("<W>" if c == SYM_W else byte_decode_str(c)))
                        for c in raw
                    ))
            print(f"    {name:10s} ({len(ids):2d}): {pcs}")
    print("\nALL 4-ARM TREND SELF-TESTS PASSED.")


if __name__ == "__main__":
    run_self_test()
