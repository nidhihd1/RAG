"""Phase 1, step 5: given a question, return the top-k most relevant chunks."""

import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from embeddings import MODEL_NAME, embed_texts, get_model, load_index


STOPWORDS = set("a an and are as at be by can do does for from how i in is it my of on or "
                "should the this to what with".split())


def tokenize(text):
    """Lowercase words and numbers, without very common words."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class BM25:
    """Keyword scoring. Rare words count more, repeats count less each time,
    and long chunks are penalised."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_length = sum(self.lengths) / len(self.lengths) or 1
        n = len(self.docs)
        df = Counter(word for d in self.docs for word in d)  # chunks containing word
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query):
        words = tokenize(query)
        out = np.zeros(len(self.docs))
        for i, (doc, length) in enumerate(zip(self.docs, self.lengths)):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_length)
            for w in words:
                if w in doc:
                    out[i] += self.idf[w] * doc[w] * (self.k1 + 1) / (doc[w] + norm)
        return out


def rrf(score_lists, c=60):
    """Reciprocal Rank Fusion: combine rankings by position, because cosine and
    BM25 scores are on different scales. Zero-score keyword results are skipped."""
    fused = np.zeros(len(score_lists[0][0]))
    for scores, positive_only in score_lists:
        for rank, i in enumerate(np.argsort(-scores, kind="stable"), start=1):
            if not positive_only or scores[i] > 0:
                fused[i] += 1 / (c + rank)
    return fused


class Retriever:
    def __init__(self, index_dir="index", model=None):
        self.vectors, self.chunks = load_index(index_dir)

        # Guard against the "different model" mistake from earlier.
        config = json.loads((Path(index_dir) / "config.json").read_text(encoding="utf-8"))
        if config["model"] != MODEL_NAME:
            raise ValueError(
                f"Index was built with '{config['model']}' but this code uses "
                f"'{MODEL_NAME}'. Rebuild the index: python embeddings.py docs"
            )

        self.model = model or get_model()
        self.bm25 = BM25([c["text"] for c in self.chunks])

    def retrieve(self, query, k=3, mode=None):
        """Return the k best chunks. mode: "vector", "bm25" or "hybrid"
        (default: the RETRIEVAL_MODE environment variable, else "vector")."""
        mode = mode or os.environ.get("RETRIEVAL_MODE", "vector")
        if mode not in {"vector", "bm25", "hybrid"}:
            raise ValueError(f"Unknown retrieval mode: {mode}")

        if mode != "bm25":
            q = embed_texts([query], self.model)[0]
            vector = self.vectors @ q          # cosine similarity
        if mode != "vector":
            keyword = self.bm25.scores(query)

        if mode == "vector":
            scores = vector
        elif mode == "bm25":
            scores = keyword
        else:
            scores = rrf([(vector, False), (keyword, True)])

        top = np.argsort(-scores, kind="stable")[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python retrieval.py "your question here" [k]')
    query = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    retriever = Retriever()
    print(f"Question: {query}\n")
    for rank, r in enumerate(retriever.retrieve(query, k), start=1):
        print(f"{rank}. [{r['chunk_id']}]  score={r['score']:.3f}")
        print(f"   {r['text'][:200]}...\n")
