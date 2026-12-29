"""
4-Arm Controlled Tokenizer Suite for Factorized BPE Scaling Experiments.

Arms (all trained on the exact same reference corpus slice, 100% lossless UTF-8):
  - std_65k        (Arm A): Standard byte-level BPE (GPT-4/cl100k style), V = 65,536
  - std_16k        (Arm B): Standard byte-level BPE (small vocab control), V = 16,384
  - fac_65k        (Arm C): Factorized BPE (<S>/<E>/<CAP>, free inter-word spaces,
                            space-absorbing ASCII punct, universal BMP letter class,
                            \\d{1,3} digits, \\n isolation), V = 65,536
  - fac_pruned_16k (Arm D): Arm C with leaf-closed surgical pure-ASCII English pruning
                            (preserving 100% non-ASCII, digits, punct, whitespace, and
                            programming keywords), V = 16,384

All arms share the exact same pre-normalization (CRLF->LF + Unicode NFC) and reserve
ID 0 for `<|endoftext|>` (used as BOS/EOS).
"""

from __future__ import annotations

import heapq
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import regex
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_EOT = "<|endoftext|>"
EOT_ID = 0

ARM_NAMES = ("std_65k", "std_16k", "fac_65k", "fac_pruned_16k")

# Private-Use-Area markers strictly disjoint from GPT-2's 256 byte-level symbols.
SYM_S = "\uE001"    # Word start (<S>)
SYM_E = "\uE002"    # Word end (<E>)
SYM_CAP = "\uE003"  # TitleCase marker (<CAP>)

# Indic / Southeast Asian virama/asat/nukta splitters excluded from wrapped letter runs.
VIRAMA_SPLITTERS = frozenset({
    "\u094D",  # Devanagari virama (halant)
    "\u093C",  # Devanagari nukta
    "\u103A",  # Myanmar asat
    "\u1039",  # Myanmar virama
    "\u1037",  # Myanmar dot below
})

# Standard programming keywords & core code suffixes protected during Arm D surgical pruning.
CODE_PROTECTED_WORDS = frozenset({
    # Python
    "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del",
    "elif", "else", "except", "false", "finally", "for", "from", "global", "if", "import",
    "in", "is", "lambda", "none", "nonlocal", "not", "or", "pass", "raise", "return",
    "true", "try", "while", "with", "yield", "self", "cls", "init", "main", "dict",
    "list", "tuple", "set", "str", "int", "float", "bool", "bytes", "len", "range",
    "print", "super", "isinstance", "enumerate", "zip", "map", "filter", "open",
    # JS / TS
    "const", "let", "var", "function", "export", "default", "interface", "type", "enum",
    "extends", "implements", "public", "private", "protected", "readonly", "static",
    "new", "this", "typeof", "instanceof", "void", "null", "undefined", "switch", "case",
    "do", "throw", "catch", "console", "log", "async", "promise", "array", "object",
    "string", "number", "boolean", "any", "unknown", "never", "props", "state", "react",
    # C / C++ / Java / Go / Rust
    "struct", "union", "typedef", "sizeof", "include", "define", "ifdef", "endif",
    "namespace", "template", "typename", "virtual", "override", "constexpr", "nullptr",
    "auto", "char", "short", "long", "double", "unsigned", "signed", "extern", "inline",
    "fn", "mut", "ref", "move", "pub", "mod", "crate", "use", "impl", "trait", "where",
    "match", "unsafe", "dyn", "vec", "option", "result", "some", "ok", "err", "box",
    "func", "package", "chan", "defer", "go", "select", "make", "append", "fmt",
    "final", "abstract", "synchronized", "throws", "boolean", "byte",
    # SQL / Web / Common identifiers & camelCase suffixes
    "table", "from", "where", "join", "left", "right", "inner", "outer", "group", "order",
    "limit", "offset", "insert", "into", "values", "update", "delete", "create", "drop",
    "alter", "index", "primary", "foreign", "key", "count", "sum", "avg", "min", "max",
    "div", "span", "html", "body", "head", "script", "style", "href", "src", "class",
    "id", "name", "data", "error", "text", "service", "field", "view", "value", "item",
    "items", "node", "path", "file", "config", "args", "kwargs", "req", "res", "http",
    "json", "utf", "url", "api", "env", "test", "assert", "mock", "async", "sync",
    "get", "set", "add", "put", "post", "run", "read", "write", "load", "save", "parse",
    "format", "check", "find", "push", "pop", "len", "size", "width", "height", "start",
    "end", "next", "prev", "first", "last", "flag", "mode", "code", "status", "msg",
    "buf", "ptr", "idx", "num", "val", "key", "keys", "out", "ret", "err", "tmp",
})

# Symmetric binary operators that absorb both leading and trailing single ASCII space.
SYMMETRIC_SPACE_OPS = frozenset({
    "+", "-", "*", "/", "=", "==", "!=", "<=", ">=", "->", "=>", "&", "|", "&&", "||",
})


def normalize_text(text: str) -> str:
    """Shared lossless normalization applied to raw text BEFORE byte accounting."""
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", text)


# ---------------------------------------------------------------------------
# GPT-2 Bijective Byte <-> Unicode Mapping (256 symbols, zero whitespace)
# ---------------------------------------------------------------------------

def _build_bytes_to_unicode() -> tuple[dict[int, str], dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2u, u2b


BYTES_TO_UNICODE, UNICODE_TO_BYTES = _build_bytes_to_unicode()
_BYTE_ENCODE_TABLE = [BYTES_TO_UNICODE[b] for b in range(256)]
_ASCII_TRANS = str.maketrans({chr(b): BYTES_TO_UNICODE[b] for b in range(128)})
BASE_256_ALPHABET = [BYTES_TO_UNICODE[b] for b in range(256)]
BASE_259_ALPHABET = BASE_256_ALPHABET + [SYM_S, SYM_E, SYM_CAP]


def byte_encode_str(s: str) -> str:
    if s.isascii():
        return s.translate(_ASCII_TRANS)
    return "".join(_BYTE_ENCODE_TABLE[b] for b in s.encode("utf-8"))


def byte_decode_str(sym_str: str) -> str:
    raw = bytes(UNICODE_TO_BYTES[c] for c in sym_str if c in UNICODE_TO_BYTES)
    return raw.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Universal BMP Wrapped-Letter Class & Factorized Pre-Tokenizer
# ---------------------------------------------------------------------------

def _is_wrapped_letter_cp(cp: int) -> bool:
    if cp > 0xFFFF:
        return False
    # Exclude CJK Ideographs and Hangul Syllables (unbounded in Claude)
    if (0x3400 <= cp <= 0x4DBF) or (0x4E00 <= cp <= 0x9FFF) or (0xF900 <= cp <= 0xFAFF):
        return False
    if 0xAC00 <= cp <= 0xD7AF:
        return False
    ch = chr(cp)
    cat = unicodedata.category(ch)
    if cat[0] == "L":
        return True
    if 0x0900 <= cp <= 0x17FF and cat in ("Mn", "Mc") and ch not in VIRAMA_SPLITTERS:
        return True
    return False


def _build_char_class_ranges() -> str:
    ranges: list[str] = []
    start = None
    prev = None
    for cp in range(0x10000):
        if _is_wrapped_letter_cp(cp):
            if start is None:
                start = prev = cp
            elif cp == prev + 1:
                prev = cp
            else:
                ranges.append(_fmt_range(start, prev))
                start = prev = cp
    if start is not None:
        ranges.append(_fmt_range(start, prev))
    return "".join(ranges)


def _fmt_range(a: int, b: int) -> str:
    def esc(cp: int) -> str:
        ch = chr(cp)
        if ch in "\\-[]^":
            return "\\" + ch
        if cp < 0x20 or cp >= 0x7F:
            return f"\\u{cp:04x}"
        return ch
    return esc(a) if a == b else f"{esc(a)}-{esc(b)}"


_WRAPPED_CLASS = _build_char_class_ranges()

# Strict total partition regex over normalized UTF-8 strings.
_FACTORIZED_CHUNK_RE = regex.compile(
    rf"(?P<W>[{_WRAPPED_CLASS}]+)"
    rf"|(?P<D>[0-9]{{1,3}})"
    rf"|(?P<NL>\n+)"
    rf"|(?P<WS>[ ]{{1,16}}|\t{{1,16}})"
    rf"|(?P<CJK>[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]+)"
    rf"|(?P<HANGUL>[\uAC00-\uD7AF]+)"
    rf"|(?P<OP>==|!=|<=|>=|->|=>|::|\+=|-=|\*=|/=|//|\*\*|&&|\|\||<<|>>|\.\.\.|\(\)|\[\]|\{{\}})"
    rf"|(?P<PRUN>[-=*#_~]{{2,8}})"
    rf"|(?P<OTHER>.)",
    regex.DOTALL,
)

# Standard GPT-4o / cl100k-style regex for Arms A & B (clean modern baseline).
STANDARD_BPE_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def is_reversible_titlecase(w: str) -> bool:
    """True iff <CAP> + lowercase(w) deterministically round-trips back to w."""
    if len(w) < 2:
        return False
    c0 = w[0]
    c0_low = c0.lower()
    if c0_low == c0 or len(c0_low) != 1:
        return False
    if c0_low.upper() != c0:
        return False
    rest = w[1:]
    if rest.lower() != rest:
        return False
    return (c0_low.upper() + rest) == w


def _is_ascii_punct_chunk(kind: str, txt: str) -> bool:
    if kind == "OP":
        return True
    if kind == "OTHER" and len(txt) == 1:
        o = ord(txt)
        return (33 <= o <= 47) or (58 <= o <= 64) or (91 <= o <= 96) or (123 <= o <= 126)
    return False


def factorize_text_to_chunks(text: str) -> list[str]:
    """
    Transform normalized UTF-8 text into a list of symbol-encoded chunks
    (each drawn strictly from BASE_259_ALPHABET, containing zero ASCII spaces).

    Guarantees 100% bijective round-trip via `defactorize_symbols("".join(chunks))`.
    """
    if not text:
        return []

    raw_chunks: list[tuple[str, str]] = [
        (m.lastgroup, m.group(0)) for m in _FACTORIZED_CHUNK_RE.finditer(text)
    ]

    # Pass 1: Elide single inter-word space ('W', ' ', 'W') and absorb single spaces into ASCII punct.
    merged: list[tuple[str, str]] = []
    i = 0
    n = len(raw_chunks)
    while i < n:
        kind, txt = raw_chunks[i]

        # Rule 1: Free inter-word space strictly between two wrapped words.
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

        # Rule 2a: Leading space before ASCII punct / operator (including symmetric ' + ' ops).
        if (
            kind == "WS"
            and txt == " "
            and i + 1 < n
            and _is_ascii_punct_chunk(raw_chunks[i + 1][0], raw_chunks[i + 1][1])
        ):
            p_kind, p_txt = raw_chunks[i + 1]
            # Symmetric space operator: ' ' + op + ' '
            if (
                p_txt in SYMMETRIC_SPACE_OPS
                and i + 2 < n
                and raw_chunks[i + 2] == ("WS", " ")
            ):
                merged.append(("P", " " + p_txt + " "))
                i += 3
                continue
            merged.append(("P", " " + p_txt))
            i += 2
            continue

        # Rule 2b: Trailing single space after ASCII punct / operator (e.g., ', ', '. ', ': ').
        if (
            _is_ascii_punct_chunk(kind, txt)
            and i + 1 < n
            and raw_chunks[i + 1] == ("WS", " ")
        ):
            merged.append(("P", txt + " "))
            i += 2
            continue

        merged.append((kind, txt))
        i += 1

    # Pass 2: Encode each chunk into BASE_259_ALPHABET.
    out: list[str] = []
    for kind, txt in merged:
        if kind == "W":
            if is_reversible_titlecase(txt):
                out.append(SYM_CAP + SYM_S + byte_encode_str(txt.lower()) + SYM_E)
            else:
                out.append(SYM_S + byte_encode_str(txt) + SYM_E)
        else:
            out.append(byte_encode_str(txt))
    return out


def factorize_text_joined(text: str) -> str:
    """Join factorized chunks with ASCII space ' ' for Rust Split(' ') pre-tokenization."""
    return " ".join(factorize_text_to_chunks(text))


def defactorize_symbols(sym_stream: str) -> str:
    """
    Exact inverse of `factorize_text_to_chunks` on concatenated token symbol strings.
    Also tolerates arbitrary/malformed symbol sequences produced by untrained models.
    """
    if not sym_stream:
        return ""

    out_parts: list[str] = []
    n = len(sym_stream)
    i = 0
    prev_ended_word = False

    while i < n:
        ch = sym_stream[i]

        if ch == SYM_CAP or ch == SYM_S:
            if prev_ended_word:
                out_parts.append(" ")
                prev_ended_word = False

            capitalize = False
            if ch == SYM_CAP:
                capitalize = True
                i += 1
                if i < n and sym_stream[i] == SYM_S:
                    i += 1
            else:
                i += 1  # consume SYM_S

            # Collect bytes until SYM_E (or next control marker / EOF)
            start = i
            while i < n and sym_stream[i] not in (SYM_E, SYM_S, SYM_CAP):
                i += 1
            word = byte_decode_str(sym_stream[start:i])
            if capitalize and word:
                word = word[0].upper() + word[1:]
            out_parts.append(word)

            if i < n and sym_stream[i] == SYM_E:
                i += 1
                prev_ended_word = True
            else:
                prev_ended_word = False
        elif ch == SYM_E:
            # Stray <E> from an untrained generator
            prev_ended_word = True
            i += 1
        else:
            prev_ended_word = False
            start = i
            while i < n and sym_stream[i] not in (SYM_E, SYM_S, SYM_CAP):
                i += 1
            out_parts.append(byte_decode_str(sym_stream[start:i]))

    return "".join(out_parts)


# ---------------------------------------------------------------------------
# Unified Arm Wrapper (encode, encode_batch, decode, vocab_size, save/load)
# ---------------------------------------------------------------------------

@dataclass
class ArmTokenizer:
    name: str
    kind: str  # "standard" or "factorized"
    backend: Tokenizer

    @property
    def vocab_size(self) -> int:
        return self.backend.get_vocab_size()

    @property
    def eot_id(self) -> int:
        tid = self.backend.token_to_id(SPECIAL_EOT)
        assert tid is not None, f"Missing {SPECIAL_EOT} in {self.name}"
        return tid

    def encode(self, text: str, already_normalized: bool = False) -> list[int]:
        if not already_normalized:
            text = normalize_text(text)
        if not text:
            return []
        if self.kind == "standard":
            return self.backend.encode(text, add_special_tokens=False).ids
        return self.backend.encode(factorize_text_joined(text), add_special_tokens=False).ids

    def encode_batch(
        self,
        texts: Sequence[str],
        already_normalized: bool = False,
        pre_factorized: Sequence[str] | None = None,
    ) -> list[list[int]]:
        if self.kind == "standard":
            if not already_normalized:
                texts = [normalize_text(t) for t in texts]
            return [enc.ids for enc in self.backend.encode_batch(list(texts), add_special_tokens=False)]
        if pre_factorized is not None:
            return [enc.ids for enc in self.backend.encode_batch(list(pre_factorized), add_special_tokens=False)]
        if not already_normalized:
            texts = [normalize_text(t) for t in texts]
        transformed = [factorize_text_joined(t) for t in texts]
        return [enc.ids for enc in self.backend.encode_batch(transformed, add_special_tokens=False)]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        if self.kind == "standard":
            return self.backend.decode(list(ids), skip_special_tokens=skip_special_tokens)
        # Reconstruct exact symbol stream from token strings (zero space insertion by backend).
        eot = self.eot_id
        pieces = []
        for tid in ids:
            if skip_special_tokens and tid == eot:
                continue
            tok = self.backend.id_to_token(int(tid))
            if tok is not None:
                pieces.append(tok)
        return defactorize_symbols("".join(pieces))

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        tok_path = directory / f"{self.name}.json"
        self.backend.save(str(tok_path))
        meta_path = directory / f"{self.name}.meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "name": self.name,
                    "kind": self.kind,
                    "vocab_size": self.vocab_size,
                    "eot_id": self.eot_id,
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls, directory: Path, name: str) -> "ArmTokenizer":
        meta = json.loads((directory / f"{name}.meta.json").read_text())
        backend = Tokenizer.from_file(str(directory / f"{name}.json"))
        return cls(name=meta["name"], kind=meta["kind"], backend=backend)


# ---------------------------------------------------------------------------
# Training Arms A, B, C and Leaf-Closed Surgical Pruning for Arm D
# ---------------------------------------------------------------------------

def train_standard_bpe(
    texts: Iterable[str],
    vocab_size: int,
    name: str,
    min_frequency: int = 2,
) -> ArmTokenizer:
    """Train Arm A (std_65k) or Arm B (std_16k) using GPT-4o-style byte-level BPE."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=Regex(STANDARD_BPE_PATTERN), behavior="isolated"),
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
    return ArmTokenizer(name=name, kind="standard", backend=tok)


def train_factorized_bpe(
    texts: Iterable[str],
    vocab_size: int,
    name: str = "fac_65k",
    min_frequency: int = 2,
) -> ArmTokenizer:
    """Train Arm C (fac_65k) using Factorized BPE (<S>/<E>/<CAP> + free spaces)."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Split(pattern=" ", behavior="removed")

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=[SPECIAL_EOT],
        initial_alphabet=BASE_259_ALPHABET,
        show_progress=False,
    )

    def _transformed_iter() -> Iterable[str]:
        for doc in texts:
            j = factorize_text_joined(doc)
            if j:
                yield j

    tok.train_from_iterator(_transformed_iter(), trainer=trainer)
    return ArmTokenizer(name=name, kind="factorized", backend=tok)


def classify_factorized_token(tok: str) -> str:
    """
    Classify a factorized BPE token into one of:
      'special', 'base', 'non_ascii', 'code_keyword', 'ascii_word', 'ascii_affix',
      'digit', 'whitespace', 'punct_other'
    """
    if tok == SPECIAL_EOT:
        return "special"
    if len(tok) == 1 and tok in BASE_259_ALPHABET:
        return "base"

    has_s = SYM_S in tok
    has_e = SYM_E in tok
    has_cap = SYM_CAP in tok
    core = tok.replace(SYM_CAP, "").replace(SYM_S, "").replace(SYM_E, "")
    raw_bytes = bytes(UNICODE_TO_BYTES[c] for c in core if c in UNICODE_TO_BYTES)

    # Any non-ASCII byte (>= 0x80) -> strictly protected
    if any(b >= 0x80 for b in raw_bytes):
        return "non_ascii"

    if not raw_bytes:
        # Pure marker merge like <CAP><S>
        return "punct_other"

    if all((65 <= b <= 90) or (97 <= b <= 122) for b in raw_bytes):
        word_low = raw_bytes.decode("ascii").lower()
        if word_low in CODE_PROTECTED_WORDS:
            return "code_keyword"
        if has_s and has_e:
            return "ascii_word"
        return "ascii_affix"

    if all(48 <= b <= 57 for b in raw_bytes):
        return "digit"
    if all(b in (9, 10, 32) for b in raw_bytes):
        return "whitespace"
    return "punct_other"


def prune_factorized_bpe(
    arm_c: ArmTokenizer,
    target_vocab_size: int = 16384,
    name: str = "fac_pruned_16k",
) -> tuple[ArmTokenizer, dict[str, int]]:
    """
    Construct Arm D (fac_pruned_16k) from Arm C via leaf-closed surgical pure-ASCII pruning.

    Matches the empirical Claude 4.6 -> 4.7+ pruning operator:
      - 100% of non-ASCII tokens preserved
      - 100% of digits, whitespace runs, punctuation/operators preserved
      - Programming keywords & core code tokens protected
      - Pure-ASCII English whole words & lower-rank affixes pruned in reverse merge-rank
        order while strictly preserving BPE merge-tree closure and surviving merge order.
    """
    raw_json = json.loads(arm_c.backend.to_str())
    model_data = raw_json["model"]
    orig_vocab: dict[str, int] = model_data["vocab"]
    raw_merges = model_data["merges"]

    # Normalize merges to list[(a, b)] across tokenizers versions (either "a b" or ["a", "b"])
    merges: list[tuple[str, str]] = []
    for m in raw_merges:
        if isinstance(m, str):
            a, b = m.split(" ")
        else:
            a, b = m[0], m[1]
        merges.append((a, b))

    # Build merge dependency DAG: merge_rank[tok] -> (rank, a, b)
    merge_of: dict[str, tuple[int, str, str]] = {}
    child_count: dict[str, int] = {tok: 0 for tok in orig_vocab}
    for rank, (a, b) in enumerate(merges):
        merged_tok = a + b
        if merged_tok in orig_vocab and merged_tok not in merge_of:
            merge_of[merged_tok] = (rank, a, b)
            child_count[a] = child_count.get(a, 0) + 1
            child_count[b] = child_count.get(b, 0) + 1

    # Prunability:
    #   Protected (None): special, base, non_ascii, code_keyword, digit, whitespace, punct_other
    #   Prunable (effective_rank): pure-ASCII English words & affixes pruned in reverse merge-rank
    #   order, with a modest preference to prune long whole words (len >= 5) before core short affixes,
    #   preserving top-frequency English words ("the", "that", "with") and core morphemes ("ing<E>"),
    #   matching the empirical Claude 4.6 -> 4.7+ pruning profile.
    def prune_priority(tok: str) -> int | None:
        if tok not in merge_of:
            return None
        cls = classify_factorized_token(tok)
        if cls not in ("ascii_word", "ascii_affix"):
            return None
        rank = merge_of[tok][0]
        core = tok.replace(SYM_CAP, "").replace(SYM_S, "").replace(SYM_E, "")
        bonus = 8000 if (cls == "ascii_word" and len(core) >= 5) else 0
        return rank + bonus

    # Max-heap ordered by effective priority (highest = pruned first).
    heap: list[tuple[int, str]] = []
    for tok in merge_of:
        prio = prune_priority(tok)
        if prio is not None and child_count[tok] == 0:
            heapq.heappush(heap, (-prio, tok))

    surviving = set(orig_vocab.keys())
    pruned_by_cat: dict[str, int] = {"ascii_word": 0, "ascii_affix": 0}

    while len(surviving) > target_vocab_size and heap:
        _neg_prio, tok = heapq.heappop(heap)
        if tok not in surviving or child_count[tok] != 0:
            continue
        surviving.remove(tok)
        cat = classify_factorized_token(tok)
        pruned_by_cat[cat] = pruned_by_cat.get(cat, 0) + 1

        _rank, a, b = merge_of[tok]
        for parent in (a, b):
            child_count[parent] -= 1
            if child_count[parent] == 0 and parent in surviving:
                prio = prune_priority(parent)
                if prio is not None:
                    heapq.heappush(heap, (-prio, parent))

    # Rebuild contiguous vocab (EOT at ID 0, then base symbols, then surviving merges in exact order)
    new_vocab: dict[str, int] = {SPECIAL_EOT: 0}
    for sym in BASE_259_ALPHABET:
        if sym in surviving and sym not in new_vocab:
            new_vocab[sym] = len(new_vocab)

    new_merges: list[tuple[str, str]] = []
    for a, b in merges:
        merged_tok = a + b
        if merged_tok in surviving and a in surviving and b in surviving:
            assert a in new_vocab and b in new_vocab, f"Merge-closure violation on {a}+{b}"
            new_merges.append((a, b))
            if merged_tok not in new_vocab:
                new_vocab[merged_tok] = len(new_vocab)

    # Add any leftover surviving tokens (defensive)
    for tok in sorted(surviving, key=lambda t: orig_vocab[t]):
        if tok not in new_vocab:
            new_vocab[tok] = len(new_vocab)

    # Construct fresh Rust BPE tokenizer preserving exact surviving merge ranks
    tok_pruned = Tokenizer(models.BPE(vocab=new_vocab, merges=new_merges))
    tok_pruned.pre_tokenizer = pre_tokenizers.Split(pattern=" ", behavior="removed")
    tok_pruned.add_special_tokens([SPECIAL_EOT])

    # Verify category breakdown of final vocabulary
    stats: dict[str, int] = {
        "orig_vocab": len(orig_vocab),
        "final_vocab": tok_pruned.get_vocab_size(),
        "pruned_ascii_word": pruned_by_cat.get("ascii_word", 0),
        "pruned_ascii_affix": pruned_by_cat.get("ascii_affix", 0),
    }
    for tok in new_vocab:
        k = f"kept_{classify_factorized_token(tok)}"
        stats[k] = stats.get(k, 0) + 1

    return ArmTokenizer(name=name, kind="factorized", backend=tok_pruned), stats


def summarize_vocab_breakdown(arm: ArmTokenizer) -> dict[str, int]:
    vocab = arm.backend.get_vocab()
    if arm.kind == "factorized":
        counts: dict[str, int] = {}
        for tok in vocab:
            c = classify_factorized_token(tok)
            counts[c] = counts.get(c, 0) + 1
        counts["total"] = len(vocab)
        return counts
    # Rough breakdown for standard BPE
    counts = {"total": len(vocab), "non_ascii": 0, "ascii": 0}
    for tok in vocab:
        if tok == SPECIAL_EOT:
            continue
        raw = bytes(UNICODE_TO_BYTES[c] for c in tok if c in UNICODE_TO_BYTES)
        if any(b >= 0x80 for b in raw):
            counts["non_ascii"] += 1
        else:
            counts["ascii"] += 1
    return counts


# ---------------------------------------------------------------------------
# Exhaustive Lossless Self-Test
# ---------------------------------------------------------------------------

STRESS_STRINGS = [
    "",
    " ",
    "  ",
    "   ",
    "\n",
    "\n\n\n",
    "\t\t  \n",
    "hello world",
    "Hello World",
    "HELLO WORLD",
    "hello  world",
    "hello, world!",
    "hello,world",
    "a + b = c / d - e * f",
    "def getUserName(user_id: int = 0) -> str:\n    return f'user_{user_id}'\n",
    "const x = arr.map((item, idx) => item?.value ?? 0);",
    "SELECT id, count(*) FROM users WHERE status != 'deleted' GROUP BY id LIMIT 10;",
    "Numbers: 0 1 12 123 1234 12345 123456 3.14159265",
    "Edge punct: (hello) [world] {a: b} \"quoted\" 'single' a--b --- === ### ...",
    "Turkish & German: İstanbul İzmir Straße größer ß",
    "French & Spanish: L'éducation française coûte 12,50 € — ¿qué tal?",
    "Vietnamese: Tiếng Việt có dấu rất đẹp và phức tạp.",
    "Russian & Greek: Привет, мир! Φιλοσοφία και Επιστήμη.",
    "Arabic & Hebrew: مرحبا بالعالم — שלום עולם!",
    "Hindi & Thai: नमस्ते दुनिया! क्षत्रिय। สวัสดีชาวโลก",
    "CJK & Hangul: 日本語のテキストと中文混合以及한국어 테스트。",
    "Emoji & Math: 🚀🎉👩‍💻 ∀x ∈ ℝⁿ, ∑ᵢ xᵢ² ≤ ∞, ﬁ ligature",
    "Mixed boundary: hello日本語world 123abc456 _foo__bar_  \t \n  end",
]


def run_self_test() -> None:
    print("1. Verifying factorize <-> defactorize bijection on 28 stress strings...")
    for s in STRESS_STRINGS:
        norm = normalize_text(s)
        chunks = factorize_text_to_chunks(norm)
        # Ensure zero ASCII spaces inside any chunk
        for c in chunks:
            assert " " not in c, f"Space leaked into chunk {c!r} for {s!r}"
        rt = defactorize_symbols("".join(chunks))
        assert rt == norm, f"Bijection mismatch!\n  in : {norm!r}\n  out: {rt!r}"
    print(f"   PASS ({len(STRESS_STRINGS)}/{len(STRESS_STRINGS)} exact UTF-8 roundtrips)")

    # Verify key Claude structural properties on factorized stream
    assert len(factorize_text_to_chunks("hello world")) == 2, "Inter-word space should be free"
    assert factorize_text_to_chunks("Hello")[0].startswith(SYM_CAP + SYM_S), "TitleCase should emit <CAP><S>"
    assert not factorize_text_to_chunks("getUserName")[0].startswith(SYM_CAP), "camelCase stays raw"
    assert factorize_text_to_chunks("hello, world")[1] == byte_encode_str(", "), "Punct absorbs trailing space"
    print("   PASS (free inter-word space, <CAP>, camelCase, punct-space verified)")

    # Train mini 4-arm suite on synthetic corpus and verify all 4 arms end-to-end
    corpus = [normalize_text(s) for s in STRESS_STRINGS * 40]
    a = train_standard_bpe(corpus, vocab_size=600, name="std_65k")
    b = train_standard_bpe(corpus, vocab_size=400, name="std_16k")
    c = train_factorized_bpe(corpus, vocab_size=600, name="fac_65k")
    d, stats = prune_factorized_bpe(c, target_vocab_size=400, name="fac_pruned_16k")

    print("2. Verifying full Rust encode <-> decode roundtrip on all 4 arms...")
    for arm in (a, b, c, d):
        for s in STRESS_STRINGS:
            norm = normalize_text(s)
            ids = arm.encode(norm, already_normalized=True)
            rt = arm.decode(ids)
            assert rt == norm, f"[{arm.name}] Roundtrip failed!\n  in : {norm!r}\n  out: {rt!r}"
        print(f"   PASS [{arm.name:14s}] vocab={arm.vocab_size:4d} eot_id={arm.eot_id}")
    print("   Arm D prune stats:", stats)
    print("ALL SELF-TESTS PASSED.")


if __name__ == "__main__":
    run_self_test()
