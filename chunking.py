"""Phase 1, step 1: load documents and split them into overlapping chunks."""

from pathlib import Path


def load_docs(folder):
    """Read every .txt / .md file under `folder`.

    Returns a list of {"source": filename, "text": full text}.
    """
    docs = []
    for path in sorted(Path(folder).glob("**/*")):
        if path.suffix.lower() in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if text:  # skip empty files
                docs.append({"source": path.name, "text": text})
    return docs


def chunk_text(text, source, chunk_size=100, overlap=20):
    """Split `text` into chunks of ~`chunk_size` words, where each chunk
    repeats the last `overlap` words of the previous one.

    Words are used as a simple stand-in for tokens (1 token is roughly 0.75
    words), so we don't need a tokenizer yet.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    step = chunk_size - overlap  # how far the window moves each time
    chunks = []

    for i, start in enumerate(range(0, len(words), step)):
        piece = words[start:start + chunk_size]
        chunks.append({
            "chunk_id": f"{source}::{i}",
            "source": source,
            "text": " ".join(piece),
        })
        # Stop once this window reaches the end, otherwise we'd add a tiny
        # extra chunk that is already fully contained in this one.
        if start + chunk_size >= len(words):
            break

    return chunks


def build_chunks(folder, chunk_size=100, overlap=20):
    """Load all documents and chunk them. Returns one flat list of chunks."""
    all_chunks = []
    for doc in load_docs(folder):
        all_chunks.extend(
            chunk_text(doc["text"], doc["source"], chunk_size, overlap)
        )
    return all_chunks


if __name__ == "__main__":
    import sys

    folder = sys.argv[1] if len(sys.argv) > 1 else "docs"
    chunks = build_chunks(folder)
    print(f"Loaded {len(chunks)} chunks from '{folder}'")
    for c in chunks[:3]:
        print(f"\n[{c['chunk_id']}] {c['text'][:150]}...")
