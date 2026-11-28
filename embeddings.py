"""Phase 1, steps 3-4: turn chunks into vectors and save them to disk.

Usage:
    python embeddings.py docs              # chunk_size=300, overlap=50
    python embeddings.py docs 100 20       # chunk_size=100, overlap=20
"""

import json
import sys
from pathlib import Path

import numpy as np

from chunking import build_chunks

MODEL_NAME = "all-MiniLM-L6-v2"
INDEX_DIR = Path("index")


def get_model(name=MODEL_NAME):
    """Load the embedding model (downloads ~90 MB the first time)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


def embed_texts(texts, model):
    """Turn a list of strings into a 2D array: one row (vector) per string.

    normalize_embeddings=True scales every vector to length 1, which means
    cosine similarity later becomes a simple dot product.
    """
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)


def build_index(docs_folder="docs", index_dir=INDEX_DIR,
                chunk_size=100, overlap=20, model=None):
    """Load docs -> chunk -> embed -> save vectors and chunk info to disk."""
    chunks = build_chunks(docs_folder, chunk_size, overlap)
    if not chunks:
        raise SystemExit(f"No .txt/.md documents found in '{docs_folder}'")

    model = model or get_model()
    vectors = embed_texts([c["text"] for c in chunks], model)

    index_dir = Path(index_dir)
    index_dir.mkdir(exist_ok=True)
    np.save(index_dir / "vectors.npy", vectors)
    (index_dir / "chunks.json").write_text(json.dumps(chunks, indent=2), encoding="utf-8")
    # Remember which model and settings built this index, because queries
    # must later be embedded with the exact same model.
    (index_dir / "config.json").write_text(json.dumps({
        "model": MODEL_NAME, "chunk_size": chunk_size, "overlap": overlap,
    }, indent=2), encoding="utf-8")

    return vectors, chunks


def load_index(index_dir=INDEX_DIR):
    """Load a saved index. Returns (vectors, chunks)."""
    index_dir = Path(index_dir)
    vectors = np.load(index_dir / "vectors.npy")
    chunks = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
    return vectors, chunks


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "docs"
    chunk_size = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    overlap = int(sys.argv[3]) if len(sys.argv) > 3 else 50

    vectors, chunks = build_index(folder, chunk_size=chunk_size, overlap=overlap)
    print(f"Settings: chunk_size={chunk_size}, overlap={overlap}")
    print(f"Embedded {len(chunks)} chunks")
    print(f"Vector matrix shape: {vectors.shape}  (chunks x dimensions)")
    print(f"Saved to '{INDEX_DIR}/'")