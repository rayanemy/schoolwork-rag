"""BM25 keyword search: finds exact terms that embeddings tend to blur (PL/SQL, msp430, Fourier)."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence

WORD = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase words without accents, so that "Transformée" matches "transformee"."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(char for char in decomposed if not unicodedata.combining(char))
    return WORD.findall(without_accents)


class KeywordIndex:
    """Okapi BM25 over a fixed list of texts."""

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._term_counts = [Counter(tokenize(text)) for text in texts]
        self._lengths = [sum(counts.values()) for counts in self._term_counts]
        self._average_length = sum(self._lengths) / max(len(self._lengths), 1)
        document_frequency: Counter[str] = Counter()
        for counts in self._term_counts:
            document_frequency.update(counts.keys())
        total = len(texts)
        self._idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def search(self, query: str, k: int, skip: Iterable[int] = ()) -> list[tuple[int, float]]:
        """Indexes and scores of the k best texts, best first, leaving out the indexes in skip."""
        terms = [term for term in set(tokenize(query)) if term in self._idf]
        skipped = set(skip)
        scores = []
        for index, counts in enumerate(self._term_counts):
            if index in skipped:
                continue
            length_ratio = self._lengths[index] / self._average_length
            score = 0.0
            for term in terms:
                frequency = counts.get(term, 0)
                if frequency:
                    saturation = frequency * (self._k1 + 1)
                    saturation /= frequency + self._k1 * (1 - self._b + self._b * length_ratio)
                    score += self._idf[term] * saturation
            if score > 0:
                scores.append((index, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:k]
