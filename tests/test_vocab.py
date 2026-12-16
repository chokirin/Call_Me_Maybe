import json
from pathlib import Path

from src.vocab import bytes_to_unicode, load_vocab


def test_bytes_to_unicode_maps_all_byte_values() -> None:
    mapping = bytes_to_unicode()

    assert len(mapping) == 256
    assert len(set(mapping.values())) == 256
    assert mapping[32] == "Ġ"


def test_load_vocab_decodes_tokens_and_skips_special_and_invalid_utf8(
    tmp_path: Path,
) -> None:
    alphabet = bytes_to_unicode()
    encoded_text = "".join(alphabet[byte] for byte in b" hello")
    invalid_utf8 = alphabet[0xC3]
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(
        json.dumps(
            {
                encoded_text: 0,
                invalid_utf8: 1,
                "<|endoftext|>": 2,
            }
        ),
        encoding="utf-8",
    )

    assert load_vocab(str(vocab_path)) == {0: " hello"}
