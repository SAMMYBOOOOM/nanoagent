"""Tool-output deduplication: repeated list items are replaced by a reference to their first appearance.

A tool result is appended to the transcript and re-sent on every later model call. When a later
result lists an item the transcript already holds (the same edge, card or record), :class:`Dedup`
writes a short reference in its place; when the item only differs in a few fields from an earlier
one, it writes the reference plus those fields. Nothing is dropped from the transcript as a whole:
the model can always read the full item in the earlier result.

Two sketches decide what is "the same":

* a :class:`Bloom` filter over item digests answers "seen before?" without a lookup for the common
  case of a new item; a hit is confirmed against the exact digest table, so a false positive never
  replaces an item that was not seen;
* a MinHash signature of an item's character shingles estimates its Jaccard similarity to the
  earlier items with the same keys; at or above ``tau`` the item is written as a difference.

Only lists of objects or strings are touched, one level deep, and only when the whole result gets
shorter even with the one-line legend that explains the references.
"""

from __future__ import annotations

import hashlib
import json
import random
import zlib
from contextvars import ContextVar
from typing import Any

SHINGLE = 4  # characters per shingle
PERMUTATIONS = 64  # MinHash signature length; the estimate's standard deviation is about 0.05 at J = 0.8
MIN_CHARS = 48  # an item shorter than this (compact JSON) is never replaced: its reference would not be shorter
_PRIME = (1 << 61) - 1
_RNG = random.Random(1115)
_COEFFS = [(_RNG.randrange(1, _PRIME), _RNG.randrange(0, _PRIME)) for _ in range(PERMUTATIONS)]
_LABEL_KEYS = ("id", "slug", "name", "company", "title")

LEGEND = (
    'Note: "=ID:LABEL" repeats, unchanged, the item LABEL of the tool result ID; '
    '{"__like__":"ID:LABEL",...} is that item with the keys given changed.'
)

# The Dedup of the run in progress. Agent.run sets it; Agent._dispatch reads it. A ContextVar, not
# an attribute of the Agent, because one Agent is shared by concurrent runs.
current: ContextVar[Dedup | None] = ContextVar("nanoagent_dedup", default=None)


class Bloom:
    """A Bloom filter over 64-bit integers: no false negatives, a small false-positive rate."""

    def __init__(self, bits: int = 1 << 20, hashes: int = 7) -> None:
        self._bits = bits
        self._hashes = hashes
        self._array = bytearray(bits // 8)

    def _positions(self, value: int) -> list[int]:
        # Double hashing: h1 + i * h2 gives the k positions from two halves of the value.
        h1, h2 = value & 0xFFFFFFFF, (value >> 32) | 1
        return [(h1 + i * h2) % self._bits for i in range(self._hashes)]

    def add(self, value: int) -> None:
        for position in self._positions(value):
            self._array[position >> 3] |= 1 << (position & 7)

    def __contains__(self, value: int) -> bool:
        return all(self._array[position >> 3] & (1 << (position & 7)) for position in self._positions(value))


def digest(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def signature(text: str) -> list[int]:
    """MinHash signature of ``text``'s character shingles."""
    shingles = {zlib.crc32(text[i : i + SHINGLE].encode()) for i in range(max(1, len(text) - SHINGLE + 1))}
    return [min((a * x + b) % _PRIME for x in shingles) for a, b in _COEFFS]


def similarity(first: list[int], second: list[int]) -> float:
    """Estimated Jaccard similarity: the share of permutations whose minimum agrees."""
    return sum(x == y for x, y in zip(first, second)) / PERMUTATIONS


def _compact(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _label(item: Any) -> str:
    if isinstance(item, dict):
        for key in _LABEL_KEYS:
            if isinstance(item.get(key), (str, int)):
                return str(item[key])[:80]
        for value in item.values():
            if isinstance(value, (str, int)):
                return str(value)[:80]
        return ""
    return str(item)[:80]


class Dedup:
    """The items one run's tool results have shown the model, and the rewriting of a new result."""

    def __init__(self, tau: float) -> None:
        if not 0.0 < tau <= 1.0:
            raise ValueError(f"tau must be in (0, 1], got {tau}")
        self._tau = tau
        self._bloom = Bloom()
        self._seen: dict[int, tuple[str, str]] = {}  # digest -> (tool_call_id, label), exact
        # items shown in full, by their keys: [tool_call_id, label, item, MinHash signature or None until needed]
        self._like: dict[tuple[str, ...], list[list[Any]]] = {}

    def compress(self, call_id: str, text: str) -> str:
        """``text`` with its repeated list items replaced, or ``text`` itself when nothing gets shorter."""
        try:
            value = json.loads(text)
        except ValueError:
            return text
        if not isinstance(value, (dict, list)):
            return text
        kept: list[tuple[str, Any]] = []  # items shown in full, to remember if the result is used
        changed = [0]
        rewritten = self._walk(value, call_id, kept, changed)
        out = text
        if changed[0]:
            candidate = f"{LEGEND}\n{_compact(rewritten)}"
            if len(candidate) < len(text):
                out = candidate
        if out is text:  # nothing was replaced, or not worth it: every item stays in full
            kept = []
            self._collect(value, kept)
        for item_text, item in kept:
            self._remember(call_id, item_text, item)
        return out

    def _walk(self, node: Any, call_id: str, kept: list[tuple[str, Any]], changed: list[int]) -> Any:
        if isinstance(node, dict):
            return {key: self._walk(child, call_id, kept, changed) for key, child in node.items()}
        if not isinstance(node, list):
            return node
        result = []
        for item in node:
            replacement = self._replace(item) if isinstance(item, (dict, str)) else None
            if replacement is None:
                result.append(item)
                if isinstance(item, (dict, str)) and len(_compact(item)) >= MIN_CHARS:
                    kept.append((_compact(item), item))
            else:
                result.append(replacement)
                changed[0] += 1
        return result

    def _collect(self, node: Any, kept: list[tuple[str, Any]]) -> None:
        """Every item of every list of ``node`` that could later be referenced, in full."""
        if isinstance(node, dict):
            for child in node.values():
                self._collect(child, kept)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, str)) and len(_compact(item)) >= MIN_CHARS:
                    kept.append((_compact(item), item))

    def _replace(self, item: Any) -> Any | None:
        text = _compact(item)
        if len(text) < MIN_CHARS:
            return None
        key = digest(text)
        if key in self._bloom and key in self._seen:  # the table confirms what the filter suggests
            call_id, label = self._seen[key]
            reference = f"={call_id}:{label}"
            return reference if len(_compact(reference)) < len(text) else None
        if not isinstance(item, dict):
            return None
        best: tuple[float, str, str, dict[str, Any]] | None = None
        mine: list[int] | None = None
        for entry in self._like.get(tuple(item), []):
            call_id, label, other, other_sig = entry
            mine = mine or signature(text)
            if other_sig is None:
                other_sig = entry[3] = signature(_compact(other))
            score = similarity(mine, other_sig)
            if score >= self._tau and (best is None or score > best[0]):
                best = (score, call_id, label, other)
        if best is None:
            return None
        _, call_id, label, other = best
        diff = {"__like__": f"{call_id}:{label}", **{k: v for k, v in item.items() if other[k] != v}}
        return diff if len(_compact(diff)) < len(text) else None

    def _remember(self, call_id: str, text: str, item: Any) -> None:
        key = digest(text)
        if key in self._seen:
            return
        self._bloom.add(key)
        self._seen[key] = (call_id, _label(item))
        if isinstance(item, dict):
            self._like.setdefault(tuple(item), []).append([call_id, _label(item), item, None])
