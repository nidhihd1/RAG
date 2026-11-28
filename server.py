"""MCP server "aegis-tools" with three tools:

    search_playbooks     - RAG search over security docs (Phase 1 pipeline)
    query_events         - recent security events for a host (SQLite, synthetic data)
    lookup_ip_reputation - reputation of an IP address (small local table)

Run directly (waits for an MCP client over stdio):
    python server.py

Test with the MCP Inspector:
    npx @modelcontextprotocol/inspector python server.py

IMPORTANT: with stdio transport, stdout is the protocol channel.
Never use print() here. Use print(..., file=sys.stderr) for debug output.
"""

import os
import sqlite3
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

HERE = Path(__file__).parent
INDEX_DIR = HERE / "index"
EVENTS_DB = HERE / "events.db"

mcp = FastMCP("aegis-tools")

# ---------------------------------------------------------------------------
# Tool 1: search_playbooks (RAG)
# ---------------------------------------------------------------------------
_retriever = None


def get_retriever():
    """Load the index and embedding model once."""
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
    Does NOT contain any information about specific hosts or IP addresses.
    Returns the top-k passages, each with its source file, similarity score
    (higher is more relevant) and text. Cite the source when using a passage.
    """
    k = max(1, min(k, 10))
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


# ---------------------------------------------------------------------------
# Tool 2: query_events (SQLite)
# ---------------------------------------------------------------------------
@mcp.tool()
def query_events(host: str, limit: int = 20) -> list[dict]:
    """Get recent security events recorded for ONE specific host, in
    chronological order (oldest first among the most recent `limit` events).

    Use this first when asked about the state of a particular machine (for
    example "is web-01 compromised?"). Each event has a timestamp, event_type
    (for example failed_login, successful_login, account_created,
    scheduled_task_created, outbound_transfer, process_start), username,
    source_ip and a detail string. Known host names: web-01, db-01,
    hr-laptop-07. Returns an empty list if the host has no events.
    """
    limit = max(1, min(limit, 100))
    if not EVENTS_DB.exists():
        return [{"error": "events.db not found. Run: python make_events_db.py"}]

    # Read-only connection + parameterised query (never build SQL from input).
    con = sqlite3.connect(f"file:{EVENTS_DB.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT timestamp, host, event_type, username, source_ip, detail "
            "FROM events WHERE host = ? ORDER BY timestamp DESC LIMIT ?",
            (host.strip(), limit),
        ).fetchall()
    finally:
        con.close()
    return [dict(r) for r in reversed(rows)]


# ---------------------------------------------------------------------------
# Tool 3: lookup_ip_reputation (local table)
# ---------------------------------------------------------------------------
# Fictional data. IPs are from reserved documentation / private ranges.
IP_REPUTATION = {
    "203.0.113.45": {
        "verdict": "malicious",
        "label": "Known brute-force source",
        "detail": "Seen in SSH password-guessing campaigns against internet-facing servers.",
    },
    "198.51.100.23": {
        "verdict": "malicious",
        "label": "Known command-and-control / data drop server",
        "detail": "Receives beacons from malware and bulk uploads of stolen data.",
    },
    "10.0.0.15": {
        "verdict": "internal",
        "label": "Internal admin jump host",
        "detail": "Company-owned machine, no known issues.",
    },
    "10.0.0.22": {
        "verdict": "internal",
        "label": "Internal backup server",
        "detail": "Company-owned machine, no known issues.",
    },
}


@mcp.tool()
def lookup_ip_reputation(ip: str) -> dict:
    """Look up the reputation of ONE IP address in the local threat-intelligence
    table. Use this on suspicious source or destination IPs found in event data.

    Returns a verdict (malicious, internal, or unknown), a short label and
    details. 'unknown' means the IP is not in the table; that is NOT evidence
    that it is safe.
    """
    ip = ip.strip()
    entry = IP_REPUTATION.get(ip)
    if entry is None:
        return {"ip": ip, "verdict": "unknown",
                "label": "No data", "detail": "IP not in the local reputation table."}
    return {"ip": ip, **entry}


if __name__ == "__main__":
    get_retriever()  # load the model BEFORE serving, so the first call is fast
    print("Retriever ready, serving over stdio.", file=sys.stderr)
    mcp.run()  # stdio transport
