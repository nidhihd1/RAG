"""Phase 2: expose the RAG retriever as an MCP server.

Run directly (waits for an MCP client over stdio):
    python server.py

Test with the MCP Inspector:
    npx @modelcontextprotocol/inspector python server.py

IMPORTANT: with stdio transport, stdout is the protocol channel.
Never use print() here. Use print(..., file=sys.stderr) for debug output.
"""

import os
import sys
from pathlib import Path

# The embedding model is already downloaded, so don't let the Hugging Face
# library try to contact the internet (that can hang or slow down startup).
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# mcp 1.x calls it FastMCP, mcp 2.x renamed it MCPServer. Support both.
try:
    from mcp.server.mcpserver import MCPServer as FastMCP  # mcp 2.x
except ImportError:
    from mcp.server.fastmcp import FastMCP                 # mcp 1.x

from retrieval import Retriever

# Absolute path, so it works no matter which folder the client launches us from.
INDEX_DIR = Path(__file__).parent / "index"

mcp = FastMCP("aegis-tools")

_retriever = None


def get_retriever():
    """Load the index and embedding model once, on first use."""
    global _retriever
    if _retriever is None:
        print("Loading retriever...", file=sys.stderr)
        _retriever = Retriever(index_dir=INDEX_DIR)
    return _retriever


@mcp.tool()
def search_playbooks(query: str, k: int = 3) -> list[dict]:
    """Search the security knowledge base (MITRE ATT&CK technique summaries and
    incident response playbooks) for passages relevant to a question.

    Use this to learn what an attack technique is, how to recognise it in logs,
    how to mitigate it, or what steps to take when responding to an incident.
    Returns the top-k passages, each with its source file, similarity score
    (higher is more relevant) and text. Cite the source when using a passage.
    """
    k = max(1, min(k, 10))  # keep k in a sane range
    results = get_retriever().retrieve(query, k)
    return [
        {
            "source": r["source"],
            "chunk_id": r["chunk_id"],
            "score": round(r["score"], 3),
            "text": r["text"],
        }
        for r in results
    ]


if __name__ == "__main__":
    get_retriever()  # load the model BEFORE serving, so the first call is fast
    print("Retriever ready, serving over stdio.", file=sys.stderr)
    mcp.run()  # stdio transport
