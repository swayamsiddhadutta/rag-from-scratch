"""BM25 keyword search, written from scratch.

score(chunk) = sum over the question's words of  IDF * TF, where

    IDF = ln(1 + (N - n + 0.5) / (n + 0.5))                 rare words count more
    TF  = f * (k1 + 1) / (f + k1 * (1 - b + b * len / avg))  repeats help less each time

N = number of chunks, n = chunks containing the word, f = times the word appears
in this chunk, len = words in this chunk, avg = average words per chunk.
"""
import math
import re
from collections import Counter


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers: "Article 21A." -> ["article", "21a"]"""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(t)) for t in texts]  # word -> f, per chunk
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_length = sum(self.lengths) / len(self.lengths)

        n_chunks = len(texts)
        containing = Counter(word for c in self.counts for word in c)  # word -> n
        self.idf = {
            word: math.log(1 + (n_chunks - n + 0.5) / (n + 0.5))
            for word, n in containing.items()
        }

    def scores(self, query: str) -> list[float]:
        """One score per chunk, in the order the chunks were given."""
        words = [w for w in tokenize(query) if w in self.idf]
        return [self._score(words, c, n) for c, n in zip(self.counts, self.lengths)]

    def _score(self, words: list[str], counts: Counter, length: int) -> float:
        length_penalty = self.k1 * (1 - self.b + self.b * length / self.avg_length)
        return sum(
            self.idf[w] * counts[w] * (self.k1 + 1) / (counts[w] + length_penalty)
            for w in words
        )

    def top(self, query: str, k: int) -> list[int]:
        """Positions of the k best chunks, best first. Chunks sharing no word are left out."""
        scores = self.scores(query)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [i for i in ranked[:k] if scores[i] > 0]
