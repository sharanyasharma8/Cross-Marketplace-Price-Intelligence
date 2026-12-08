"""Text normalization and interpretable string comparisons."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

_WORD_RE = re.compile(r"(?u)\b\w+\b")
_MODEL_RE = re.compile(r"(?=[a-z0-9]*[a-z])(?=[a-z0-9]*\d)[a-z0-9]{3,}")
_NUMBER_RE = re.compile(
    r"(?<![a-z0-9])\d+(?:\.\d+)?\s?"
    r"(?:gb|tb|mb|mah|hz|khz|w|kw|inch|in|cm|mm|kg|g|mg|ml|l|oz|pack|packs|pcs|count)?\b",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(r"\s+")


def normalize_text(value: str | None) -> str:
    """Normalize a text attribute without consulting any labels or identifiers."""
    if value is None:
        return ""
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)
    return _UNIT_RE.sub(" ", value).strip()


def tokens(value: str | None) -> set[str]:
    return set(_WORD_RE.findall(normalize_text(value)))


def token_jaccard(left: str | None, right: str | None) -> float:
    a, b = tokens(left), tokens(right)
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def normalized_edit_similarity(left: str | None, right: str | None) -> float:
    """Return 1 - normalized Levenshtein distance using O(min(n, m)) memory."""
    a, b = normalize_text(left), normalize_text(right)
    if not a or not b:
        return float(bool(a) and bool(b))
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (char_a != char_b),
                )
            )
        previous = current
    return 1.0 - previous[-1] / max(len(a), len(b))


def character_jaccard(left: str | None, right: str | None, n: int = 3) -> float:
    a, b = normalize_text(left).replace(" ", ""), normalize_text(right).replace(" ", "")
    if len(a) < n or len(b) < n:
        return 1.0 if a and a == b else 0.0
    grams_a = {a[i : i + n] for i in range(len(a) - n + 1)}
    grams_b = {b[i : i + n] for i in range(len(b) - n + 1)}
    return len(grams_a & grams_b) / len(grams_a | grams_b)


def model_numbers(value: str | None) -> set[str]:
    """Extract alphanumeric model-like tokens while excluding common unit suffixes."""
    excluded = {"gb", "tb", "mb", "mah", "hz", "khz", "kw", "inch", "cm", "mm", "kg", "mg", "ml"}
    found = set(_MODEL_RE.findall(normalize_text(value)))
    return {item for item in found if item not in excluded and not item.endswith(tuple(excluded))}


def numeric_specs(value: str | None) -> set[str]:
    """Extract numeric quantities while preserving decimal points and units."""
    if value is None:
        return set()
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    values = set()
    for match in _NUMBER_RE.finditer(text):
        item = _UNIT_RE.sub("", match.group(0))
        if item:
            values.add(item)
    return values


def sequence_similarity(left: str | None, right: str | None) -> float:
    a, b = normalize_text(left), normalize_text(right)
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()
