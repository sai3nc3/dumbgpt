"""Character-level tokenizer for Mini-GPT.

Maps individual characters to integer token IDs with deterministic vocabulary
ordering and reserved special tokens for unknown, beginning-of-sequence, and
end-of-sequence markers.
"""

from __future__ import annotations

from typing import Any, Sequence

UNK_TOKEN = "<unk>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
SPECIAL_TOKENS = [UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]


class CharTokenizer:
    """Deterministic character-level tokenizer with safe OOD handling."""

    def __init__(self, chars: Sequence[str]) -> None:
        if isinstance(chars, (str, bytes)) or not isinstance(chars, Sequence):
            raise TypeError("chars must be a sequence of single-character strings.")

        cleaned_chars: list[str] = []
        seen: set[str] = set()
        for ch in chars:
            if not isinstance(ch, str) or len(ch) != 1:
                raise ValueError(
                    f"Every vocabulary entry must be a 1-character string, got {ch!r}."
                )
            if ch in seen:
                raise ValueError(f"Duplicate character in vocabulary: {ch!r}.")
            seen.add(ch)
            cleaned_chars.append(ch)

        self.chars: list[str] = cleaned_chars
        self.id_to_token: list[str] = list(SPECIAL_TOKENS) + self.chars
        self.char_to_id: dict[str, int] = {
            ch: idx + len(SPECIAL_TOKENS) for idx, ch in enumerate(self.chars)
        }

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        """Build a deterministic tokenizer from all unique characters in text."""
        if not isinstance(text, str):
            raise TypeError("text must be a str.")
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        """Total vocabulary size including reserved special tokens."""
        return len(self.id_to_token)

    @property
    def unk_id(self) -> int:
        """Token ID reserved for unknown/out-of-distribution characters."""
        return 0

    @property
    def bos_id(self) -> int:
        """Token ID reserved for beginning-of-sequence."""
        return 1

    @property
    def eos_id(self) -> int:
        """Token ID reserved for end-of-sequence."""
        return 2

    def count_unknowns(self, text: str) -> int:
        """Count characters in text that are outside the known character vocabulary."""
        if not isinstance(text, str):
            raise TypeError("text must be a str.")
        return sum(1 for ch in text if ch not in self.char_to_id)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Convert text into token IDs, mapping unknown characters to unk_id."""
        if not isinstance(text, str):
            raise TypeError("text must be a str.")

        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for ch in text:
            ids.append(self.char_to_id.get(ch, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(
        self,
        ids: Sequence[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Convert token IDs back into a string without failing on out-of-range IDs."""
        pieces: list[str] = []
        special_count = len(SPECIAL_TOKENS)
        vocab_len = len(self.id_to_token)

        for raw_id in ids:
            if isinstance(raw_id, bool) or not isinstance(raw_id, int):
                try:
                    token_id = int(raw_id)
                except (TypeError, ValueError):
                    continue
            else:
                token_id = raw_id

            if token_id < 0 or token_id >= vocab_len:
                if not skip_special_tokens:
                    pieces.append(UNK_TOKEN)
                continue

            if skip_special_tokens and token_id < special_count:
                continue

            pieces.append(self.id_to_token[token_id])

        return "".join(pieces)

    def to_dict(self) -> dict[str, Any]:
        """Serialize tokenizer vocabulary into a JSON-safe dictionary."""
        return {
            "chars": list(self.chars),
            "special_tokens": list(SPECIAL_TOKENS),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CharTokenizer:
        """Reconstruct a CharTokenizer from a serialized dictionary."""
        if not isinstance(data, dict):
            raise TypeError("Tokenizer payload must be a dictionary.")

        if "special_tokens" in data and list(data["special_tokens"]) != SPECIAL_TOKENS:
            raise ValueError(
                f"Unexpected special_tokens {data['special_tokens']!r}; "
                f"expected {SPECIAL_TOKENS!r}."
            )

        if "chars" not in data:
            raise ValueError("Tokenizer payload is missing required 'chars' field.")

        return cls(data["chars"])
