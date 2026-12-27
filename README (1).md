# Security Investigation Agent: RAG from scratch + MCP

An LLM agent that answers questions such as "Is web-01 compromised?" by calling tools over the Model Context Protocol (MCP, Python SDK v2). It checks host events and IP reputation, searches security playbooks with a retrieval pipeline written from scratch, and cites its evidence.

All events, hosts and IP reputation entries are **synthetic**.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> A[agent.py]
    A <--> L[LLM, OpenAI-compatible API]
    A <-->|MCP over stdio| S[server.py]
    S --> E[query_events: events.db]
    S --> I[lookup_ip_reputation: local table]
    S --> P[search_playbooks: vector index of docs/]
```

The retriever splits documents into overlapping word chunks, embeds them with `all-MiniLM-L6-v2` and ranks them by cosine similarity using NumPy. BM25 keyword search and a hybrid of the two (Reciprocal Rank Fusion) are also available: set `RETRIEVAL_MODE` to `vector` (default), `bm25` or `hybrid`. It uses no vector database or RAG framework.

## Setup

Needs Python 3.10 or later.

```bash
pip install -r requirements.txt
python make_events_db.py
python embeddings.py docs 100 20   # build the index (downloads the model once)
```

The MCP server runs the embedding model offline, so build the index first.

## Run

Gemini is the default (PowerShell):

```powershell
$env:GEMINI_API_KEY="your-key-here"
python agent.py "Is web-01 compromised? What should we do?"
```

To use a local model through Ollama:

```powershell
$env:LLM_BASE_URL="http://localhost:11434/v1"
$env:LLM_API_KEY="ollama"
$env:LLM_MODEL="qwen2.5"
python agent.py
```

## Evaluation

```bash
python eval.py         # retriever: Hit Rate@1, Hit Rate@k, MRR (18 questions)
python compare_retrieval.py 3   # vector vs BM25 vs hybrid
python eval_agent.py   # agent: tools, IP lookups, step budget, verdict, citations (7 cases)
```

Agent results, one run per prompt version (recorded before the move to MCP SDK v2):

| Prompt | Fully passed | Failures |
|---|---|---|
| v1 | 5/7 | web-01: missed an IP lookup. db-01: made unnecessary lookups |
| v2 | 7/7 | none |

Set `PROMPT_V=1` to run the original prompt. The prompt injection case passed with both versions.

## Safeguards

- The agent stops after 6 model turns.
- Event queries are read-only and parameterised.
- Prompt v2 tells the model to treat tool results as untrusted data.

## Limitations

- The test set is small and hand-written, and each case was run once.
- The citation check confirms that a timestamp or source is mentioned, not that it supports the claim.
- IP reputation is a four-entry local table.

## Files

| File | Purpose |
|---|---|
| `chunking.py`, `embeddings.py`, `retrieval.py` | RAG pipeline |
| `server.py` | MCP server with the three tools |
| `agent.py` | Agent loop |
| `compare_retrieval.py` | Compares the three retrieval modes |
| `eval.py`, `eval_agent.py` | Retriever and agent evaluation |
| `make_events_db.py` | Creates the synthetic events |
| `list_models.py` | Lists the models your API offers |
| `docs/` | Sample playbooks written for testing |
