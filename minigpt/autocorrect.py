"""Lightweight English dictionary and fast SymSpell/Damerau-Levenshtein autocorrector.

Used as a post-word decoding layer in MiniGPT: whenever next-token sampling emits
a word-ending space/whitespace token, the previously generated word is checked
against this lightweight English dictionary. If it is not a recognized word, it
is rewritten in-place to the closest dictionary match (preserving casing and
attached punctuation) before the Transformer recalculates the next token's
probability distribution.

This module uses ONLY the Python standard library.
"""

from __future__ import annotations

import difflib
import math
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

DEFAULT_DICT_PATH = Path(__file__).resolve().parent.parent / "data" / "english_dictionary.txt"

# Common valid English & Shakespearean contractions (lowercase).
KNOWN_CONTRACTIONS: Set[str] = {
    "aren't",
    "can't",
    "couldn't",
    "didn't",
    "doesn't",
    "don't",
    "e'er",
    "hadn't",
    "hasn't",
    "haven't",
    "he'd",
    "he'll",
    "he's",
    "here's",
    "how's",
    "i'd",
    "i'll",
    "i'm",
    "i've",
    "isn't",
    "it'd",
    "it'll",
    "it's",
    "let's",
    "ne'er",
    "o'er",
    "shan't",
    "she'd",
    "she'll",
    "she's",
    "shouldn't",
    "that's",
    "there's",
    "they'd",
    "they'll",
    "they're",
    "they've",
    "'tis",
    "'twas",
    "wasn't",
    "we'd",
    "we'll",
    "we're",
    "we've",
    "weren't",
    "what's",
    "where's",
    "who's",
    "won't",
    "wouldn't",
    "you'd",
    "you'll",
    "you're",
    "you've",
}

# Built-in fallback mini-dictionary if the data file is absent in isolated unit tests.
FALLBACK_CORE_WORDS: Dict[str, int] = {
    "a": 3000,
    "i": 3000,
    "o": 800,
    "the": 6200,
    "and": 5600,
    "to": 4900,
    "of": 3700,
    "you": 3100,
    "my": 3100,
    "that": 2500,
    "in": 2300,
    "is": 2000,
    "not": 2000,
    "for": 1900,
    "with": 1800,
    "me": 1700,
    "it": 1700,
    "be": 1700,
    "your": 1600,
    "his": 1500,
    "this": 1500,
    "but": 1500,
    "he": 1500,
    "have": 1400,
    "as": 1400,
    "thou": 1400,
    "what": 1300,
    "so": 1200,
    "will": 1200,
    "shall": 1100,
    "all": 1100,
    "we": 1000,
    "are": 1000,
    "love": 950,
    "good": 900,
    "king": 850,
    "lord": 850,
    "now": 820,
    "from": 800,
    "through": 650,
    "wherefore": 300,
    "romeo": 450,
    "juliet": 380,
    "citizen": 320,
    "citizens": 240,
    "speak": 480,
    "spoke": 220,
    "light": 420,
    "night": 520,
    "heart": 540,
    "world": 460,
    "hello": 350,
    "friend": 360,
}

_REPEAT_3PLUS_RE = re.compile(r"(.)\1{2,}")
_LAST_WORD_BEFORE_SPACE_RE = re.compile(r"(\S+)([ \n\t])$")


@dataclass(frozen=True)
class AutocorrectEvent:
    """Record of a single word-boundary check or rewrite."""

    original_token: str
    corrected_token: str
    original_word: str
    corrected_word: str
    changed: bool
    in_dictionary: bool
    edit_distance: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_token": self.original_token,
            "corrected_token": self.corrected_token,
            "original_word": self.original_word,
            "corrected_word": self.corrected_word,
            "changed": self.changed,
            "in_dictionary": self.in_dictionary,
            "edit_distance": self.edit_distance,
        }


def damerau_levenshtein(a: str, b: str, max_dist: int = 4) -> int:
    """Optimal String Alignment (restricted Damerau-Levenshtein) edit distance.

    Counts insertions, deletions, substitutions, and adjacent transpositions
    (such as 'teh' -> 'the') each as cost 1, with early exit above `max_dist`.
    """
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if la == 0:
        return lb
    if lb == 0:
        return la

    prev2: List[int] = []
    prev1 = list(range(lb + 1))

    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        row_min = cur[0]
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cb = b[j - 1]
            cost = 0 if ca == cb else 1
            val = min(
                prev1[j] + 1,         # deletion
                cur[j - 1] + 1,       # insertion
                prev1[j - 1] + cost,  # substitution
            )
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                val = min(val, prev2[j - 2] + 1)  # adjacent transposition
            cur[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2 = prev1
        prev1 = cur

    return prev1[lb]


def _apply_casing(template: str, target_lower: str) -> str:
    """Transfer casing style (ALLCAPS, TitleCase, lowercase) from template to target."""
    if not template or not target_lower:
        return target_lower
    if target_lower == "i" and template[0].isupper():
        return "I"
    if len(template) > 1 and template.isupper():
        return target_lower.upper()
    if template[0].isupper():
        return target_lower[0].upper() + target_lower[1:]
    return target_lower


def _generate_deletes1(word: str) -> Set[str]:
    return {word[:i] + word[i + 1 :] for i in range(len(word))}


def _generate_deletes2(word: str) -> Set[str]:
    out: Set[str] = set()
    n = len(word)
    for i in range(n):
        d1 = word[:i] + word[i + 1 :]
        for j in range(i, len(d1)):
            out.add(d1[:j] + d1[j + 1 :])
    return out


class LightweightAutocorrector:
    """Sub-millisecond English dictionary & SymSpell/Damerau-Levenshtein autocorrector."""

    def __init__(
        self,
        dictionary_path: Optional[Path] = DEFAULT_DICT_PATH,
        word_freqs: Optional[Dict[str, int]] = None,
    ) -> None:
        self.word_freq: Dict[str, int] = {}

        if word_freqs is not None:
            for w, freq in word_freqs.items():
                wl = w.strip().lower()
                if wl and wl.isalpha():
                    self.word_freq[wl] = max(1, int(freq))
        elif dictionary_path is not None and Path(dictionary_path).is_file():
            raw = Path(dictionary_path).read_text(encoding="utf-8", errors="strict")
            for line in raw.splitlines():
                parts = line.strip().split()
                if not parts:
                    continue
                wl = parts[0].lower()
                if not wl.isalpha():
                    continue
                freq = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
                self.word_freq[wl] = max(1, freq)

        if not self.word_freq:
            self.word_freq = dict(FALLBACK_CORE_WORDS)

        # Sort words by descending frequency for fast tie-breaking and Tier-3 fallback.
        sorted_words = sorted(
            self.word_freq.items(), key=lambda kv: (-kv[1], kv[0])
        )
        self.top_words: List[str] = [w for w, _ in sorted_words[:3000]]

        # Build SymSpell 1-delete and 2-delete lookup tables.
        self.deletes1: Dict[str, List[str]] = {}
        self.deletes2: Dict[str, List[str]] = {}

        for word, _ in sorted_words:
            wlen = len(word)
            if wlen >= 2:
                for d1 in _generate_deletes1(word):
                    bucket = self.deletes1.get(d1)
                    if bucket is None:
                        self.deletes1[d1] = [word]
                    elif len(bucket) < 24:
                        bucket.append(word)
            if 3 <= wlen <= 12:
                for d2 in _generate_deletes2(word):
                    bucket2 = self.deletes2.get(d2)
                    if bucket2 is None:
                        self.deletes2[d2] = [word]
                    elif len(bucket2) < 16:
                        bucket2.append(word)

    @property
    def vocab_count(self) -> int:
        return len(self.word_freq)

    def is_known_word(self, word: str) -> bool:
        """Return True if `word` (case-insensitive) is in the dictionary or contractions."""
        wl = word.lower()
        if wl in self.word_freq or wl in KNOWN_CONTRACTIONS:
            return True
        if wl.endswith("'s") and len(wl) > 2 and wl[:-2] in self.word_freq:
            return True
        return False

    def _find_best_alpha_match(
        self,
        raw_alpha: str,
        allowed_chars: Optional[Set[str]] = None,
        max_word_len: Optional[int] = None,
    ) -> Tuple[str, int, bool]:
        """Return (best_lowercase_word, edit_distance, already_in_dict)."""
        w = raw_alpha.lower()
        if self.is_known_word(w):
            return w, 0, True

        def fits(cand: str) -> bool:
            if max_word_len is not None and len(cand) > max_word_len:
                return False
            if allowed_chars is not None:
                cased = _apply_casing(raw_alpha, cand)
                if any(ch not in allowed_chars for ch in cased):
                    return False
            return True

        # Quick repeat-collapse check: e.g. 'lovvvve' -> 'love', 'helllo' -> 'hello'
        collapsed1 = _REPEAT_3PLUS_RE.sub(r"\1", w)
        collapsed2 = _REPEAT_3PLUS_RE.sub(r"\1\1", w)
        for col in (collapsed1, collapsed2):
            if col != w and col in self.word_freq and fits(col):
                return col, max(1, abs(len(w) - len(col))), False

        # Collect SymSpell candidates up to edit distance 2
        candidates: Set[str] = set()
        if w in self.deletes1:
            candidates.update(self.deletes1[w])
        if w in self.deletes2:
            candidates.update(self.deletes2[w])

        d1_set = _generate_deletes1(w) if len(w) >= 2 else set()
        for d1 in d1_set:
            if d1 in self.word_freq:
                candidates.add(d1)
            if d1 in self.deletes1:
                candidates.update(self.deletes1[d1])
            if d1 in self.deletes2:
                candidates.update(self.deletes2[d1])

        if 3 <= len(w) <= 13:
            for d2 in _generate_deletes2(w):
                if d2 in self.word_freq:
                    candidates.add(d2)
                if d2 in self.deletes1:
                    candidates.update(self.deletes1[d2])
                if d2 in self.deletes2:
                    candidates.update(self.deletes2[d2])

        best_word: Optional[str] = None
        best_dist = 99
        best_score = -1e9

        for cand in candidates:
            if not fits(cand):
                continue
            dist = damerau_levenshtein(w, cand, max_dist=2)
            if dist > 2:
                continue
            freq = self.word_freq.get(cand, 1)
            # Strongly prioritize smaller edit distance, then matching first/last letter & log frequency.
            score = (
                -10.0 * dist
                + (1.8 if cand[0] == w[0] else 0.0)
                + (0.6 if cand[-1] == w[-1] else 0.0)
                - 0.2 * abs(len(cand) - len(w))
                + math.log10(freq + 1.0)
            )
            if score > best_score:
                best_score = score
                best_word = cand
                best_dist = dist

        if best_word is not None:
            return best_word, best_dist, False

        # Tier-3 Fallback for 3+ edit hallucinations (e.g. 'whrfore' or 'xqzpt')
        wlen = len(w)
        best_fallback: Optional[str] = None
        best_fb_score = -1e9
        for cand in self.top_words:
            if abs(len(cand) - wlen) > 3 or not fits(cand):
                continue
            ratio = difflib.SequenceMatcher(None, w, cand).ratio()
            freq = self.word_freq.get(cand, 1)
            fb_score = (
                ratio * 5.0
                + (0.9 if cand[0] == w[0] else 0.0)
                + 0.25 * math.log10(freq + 1.0)
            )
            if fb_score > best_fb_score:
                best_fb_score = fb_score
                best_fallback = cand

        if best_fallback is not None:
            dist_est = damerau_levenshtein(w, best_fallback, max_dist=max(len(w), len(best_fallback)))
            return best_fallback, max(1, dist_est), False

        return w, 0, False

    def correct_token(
        self,
        raw_token: str,
        allowed_chars: Optional[Set[str]] = None,
        max_token_len: Optional[int] = None,
    ) -> AutocorrectEvent:
        """Check one whitespace-delimited token and rewrite its core word if misspelled."""
        if not raw_token:
            return AutocorrectEvent("", "", "", "", False, True, 0)

        # Preserve leading/trailing punctuation while keeping `'tis` / `'twas` intact.
        n = len(raw_token)
        start = 0
        while start < n and not raw_token[start].isalpha():
            if raw_token[start] == "'" and raw_token[start:].lower().startswith(("'tis", "'twas")):
                break
            start += 1

        end = n
        while end > start and not raw_token[end - 1].isalpha():
            end -= 1

        if start >= end:
            # Pure punctuation or digits — nothing to spell-check.
            return AutocorrectEvent(raw_token, raw_token, "", "", False, True, 0)

        leading = raw_token[:start]
        core = raw_token[start:end]
        trailing = raw_token[end:]

        # Skip mixed alphanumeric tokens like 'v2' or '3rd'
        if any(ch.isdigit() for ch in core):
            return AutocorrectEvent(raw_token, raw_token, core, core, False, True, 0)

        core_lower = core.lower()
        if core_lower in KNOWN_CONTRACTIONS or core_lower in self.word_freq:
            return AutocorrectEvent(raw_token, raw_token, core, core, False, True, 0)

        max_core_len: Optional[int] = None
        if max_token_len is not None:
            max_core_len = max(1, max_token_len - len(leading) - len(trailing))

        # Handle possessive `'s` (e.g. "Romeo's" or "Romeoo's" -> "Romeo's")
        if core_lower.endswith("'s") and len(core) > 2 and core[:-2].isalpha():
            stem = core[:-2]
            suffix = core[-2:]
            stem_max = (max_core_len - 2) if (max_core_len is not None and max_core_len > 2) else None
            best_stem, dist, in_dict = self._find_best_alpha_match(
                stem, allowed_chars=allowed_chars, max_word_len=stem_max
            )
            if in_dict:
                return AutocorrectEvent(raw_token, raw_token, core, core, False, True, 0)
            corrected_core = _apply_casing(stem, best_stem) + suffix
            rebuilt = leading + corrected_core + trailing
            if max_token_len is not None and len(rebuilt) > max_token_len:
                return AutocorrectEvent(raw_token, raw_token, core, core, False, False, 0)
            changed = rebuilt != raw_token
            return AutocorrectEvent(raw_token, rebuilt, core, corrected_core, changed, False, dist)

        # Handle hyphenated compounds (e.g. "well-knwn" -> "well-known")
        if "-" in core and all(part.isalpha() for part in core.split("-") if part):
            parts = core.split("-")
            fixed_parts: List[str] = []
            total_dist = 0
            all_in_dict = True
            for part in parts:
                if not part:
                    fixed_parts.append(part)
                    continue
                best_p, d_p, in_d = self._find_best_alpha_match(part, allowed_chars=allowed_chars)
                if not in_d:
                    all_in_dict = False
                total_dist += d_p
                fixed_parts.append(_apply_casing(part, best_p))
            corrected_core = "-".join(fixed_parts)
            rebuilt = leading + corrected_core + trailing
            if max_token_len is not None and len(rebuilt) > max_token_len:
                return AutocorrectEvent(raw_token, raw_token, core, core, False, all_in_dict, 0)
            changed = rebuilt != raw_token
            return AutocorrectEvent(
                raw_token, rebuilt, core, corrected_core, changed, all_in_dict, total_dist
            )

        # Plain alphabetic word (strip any stray internal punctuation if not a known contraction)
        if not core.isalpha():
            alpha_only = "".join(ch for ch in core if ch.isalpha())
            if not alpha_only:
                return AutocorrectEvent(raw_token, raw_token, core, core, False, True, 0)
            best_w, dist, _ = self._find_best_alpha_match(
                alpha_only, allowed_chars=allowed_chars, max_word_len=max_core_len
            )
            corrected_core = _apply_casing(alpha_only, best_w)
            rebuilt = leading + corrected_core + trailing
            if max_token_len is not None and len(rebuilt) > max_token_len:
                return AutocorrectEvent(raw_token, raw_token, core, core, False, False, 0)
            return AutocorrectEvent(
                raw_token, rebuilt, core, corrected_core, rebuilt != raw_token, False, max(1, dist)
            )

        best_w, dist, in_dict = self._find_best_alpha_match(
            core, allowed_chars=allowed_chars, max_word_len=max_core_len
        )
        if in_dict:
            return AutocorrectEvent(raw_token, raw_token, core, core, False, True, 0)

        corrected_core = _apply_casing(core, best_w)
        rebuilt = leading + corrected_core + trailing
        if max_token_len is not None and len(rebuilt) > max_token_len:
            return AutocorrectEvent(raw_token, raw_token, core, core, False, False, 0)
        return AutocorrectEvent(
            raw_token, rebuilt, core, corrected_core, rebuilt != raw_token, False, dist
        )

    def correct_last_word_after_space(
        self,
        generated_text: str,
        allowed_chars: Optional[Set[str]] = None,
        max_total_len: Optional[int] = None,
    ) -> Tuple[str, Optional[AutocorrectEvent]]:
        """When `generated_text` ends with a space/whitespace token, validate & rewrite the last word."""
        match = _LAST_WORD_BEFORE_SPACE_RE.search(generated_text)
        if not match:
            return generated_text, None

        raw_token = match.group(1)
        delimiter = match.group(2)
        prefix = generated_text[: match.start(1)]

        max_tok_len: Optional[int] = None
        if max_total_len is not None:
            max_tok_len = max_total_len - len(prefix) - len(delimiter)
            if max_tok_len <= 0:
                return generated_text, None

        event = self.correct_token(
            raw_token,
            allowed_chars=allowed_chars,
            max_token_len=max_tok_len,
        )
        if not event.changed:
            return generated_text, event

        rewritten = prefix + event.corrected_token + delimiter
        return rewritten, event


_DEFAULT_INSTANCE: Optional[LightweightAutocorrector] = None


def get_default_autocorrector() -> LightweightAutocorrector:
    """Return the cached process-wide LightweightAutocorrector instance."""
    global _DEFAULT_INSTANCE
    if _DEFAULT_INSTANCE is None:
        _DEFAULT_INSTANCE = LightweightAutocorrector()
    return _DEFAULT_INSTANCE
