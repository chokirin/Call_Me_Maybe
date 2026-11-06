"""Load the tokenizer vocabulary as a mapping of token id -> real text.

Byte-level BPE tokenizers (GPT-2, Qwen) store tokens with a reversible
byte -> unicode alphabet, e.g. ``Ġ`` stands for a space. This module
undoes that mapping so the constrained decoder can reason about the
actual characters a token would add to the output.
"""

import json
from typing import Any


def bytes_to_unicode() -> dict[int, str]:
    """Return the GPT-2 byte -> printable-unicode alphabet."""
    keep = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = keep[:]
    extra = 0
    for byte in range(256):
        if byte not in keep:
            keep.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(keep, chars)}


def _extract_token_table(raw: Any) -> dict[str, int]:
    """Accept either a plain vocab.json or a tokenizer.json layout."""
    if isinstance(raw, dict) and isinstance(raw.get("model"), dict):
        raw = raw["model"].get("vocab", {})
    if not isinstance(raw, dict):
        raise ValueError("Unrecognised vocabulary file format.")
    return {str(tok): int(tid) for tok, tid in raw.items()}


def load_vocab(path: str) -> dict[int, str]:
    """Read the vocabulary file and decode every token to plain text.

    Special tokens (``<|...|>``), empty tokens and tokens that are not
    valid UTF-8 on their own (partial multi-byte characters) are left
    out, so they can never be generated.

    Args:
        path: Path returned by ``get_path_to_vocab_file()``.

    Returns:
        Mapping of token id to decoded text.

    Raises:
        ValueError: If the file is missing, unreadable or malformed.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            table = _extract_token_table(json.load(handle))
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot load vocabulary {path!r}: {exc}")
    back = {ch: byte for byte, ch in bytes_to_unicode().items()}
    vocab: dict[int, str] = {}
    for token, tid in table.items():
        if token.startswith("<|") and token.endswith("|>"):
            continue
        try:
            text = bytes(back[ch] for ch in token).decode("utf-8")
        except (KeyError, UnicodeDecodeError):
            continue
        if text:
            vocab[tid] = text
    return vocab