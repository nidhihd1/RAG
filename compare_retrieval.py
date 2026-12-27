"""Compare vector, BM25 and hybrid retrieval on the questions in eval.py.

Usage: python compare_retrieval.py [k]
"""

import sys

from eval import TESTS
from retrieval import Retriever

k = int(sys.argv[1]) if len(sys.argv) > 1 else 3
retriever = Retriever()

print(f"{'mode':<8}{'Hit@1':>8}{f'Hit@{k}':>8}{f'MRR@{k}':>8}")
for mode in ("vector", "bm25", "hybrid"):
    ranks = []
    for question, expected in TESTS:
        sources = [r["source"] for r in retriever.retrieve(question, k, mode)]
        ranks.append(next((i for i, s in enumerate(sources, 1) if s in expected), None))
    n = len(ranks)
    print(f"{mode:<8}{sum(r == 1 for r in ranks) / n:>8.0%}"
          f"{sum(r is not None for r in ranks) / n:>8.0%}"
          f"{sum(1 / r for r in ranks if r) / n:>8.3f}")
