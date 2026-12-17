"""Lexical retrieval with Okapi BM25. No dependencies, runs anywhere (including on a phone),
and is strong on spec-sheet questions, which are full of model numbers and units."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "the",
        "this",
        "to",
        "what",
        "when",
        "which",
        "with",
        "you",
        "your",
        "much",
        "many",
        "there",
        "their",
        "does",
        "did",
    ]
)


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        tokens.append(tok)
        # "vt-ut40" should also match "ut40"
        if "-" in tok:
            tokens.extend(part for part in tok.split("-") if part and part not in STOPWORDS)
    return tokens


@dataclass
class ScoredDoc:
    index: int
    score: float


class BM25Index:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(d) for d in documents]
        self.doc_freqs = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avg_len = sum(self.doc_lens) / max(len(self.doc_lens), 1)
        df: Counter[str] = Counter()
        for freqs in self.doc_freqs:
            df.update(freqs.keys())
        n = len(documents)
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def search(self, query: str, k: int = 5) -> list[ScoredDoc]:
        q_terms = tokenize(query)
        scores = []
        for i, freqs in enumerate(self.doc_freqs):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.doc_lens[i] / self.avg_len)
            for term in q_terms:
                tf = freqs.get(term)
                if tf:
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            if score > 0:
                scores.append(ScoredDoc(i, score))
        scores.sort(key=lambda s: s.score, reverse=True)
        return scores[:k]
