"""Phase 1, step 5: given a question, return the top-k most relevant chunks."""

import json
import sys
from pathlib import Path

import numpy as np

from embeddings import MODEL_NAME, embed_texts, get_model, load_index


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

    def retrieve(self, query, k=3):
        """Return the k best-matching chunks, each with a similarity score."""
        q = embed_texts([query], self.model)[0]      # embed the question (same model)
        scores = self.vectors @ q                     # cosine similarity vs every chunk
        top = np.argsort(scores)[::-1][:k]            # indices of the highest scores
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
