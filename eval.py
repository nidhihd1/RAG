"""
eval.py - measure how good the retriever is.

Usage:
    python eval.py          # evaluates with k=3
    python eval.py 5        # evaluates with k=5

Works with retrieval.py whether it exposes a function `retrieve(query, k)`
or a class `Retriever` with a search-style method.
"""

import sys
import retrieval

# ---------------------------------------------------------------
# Ground truth: question -> expected source file(s)
# ---------------------------------------------------------------
TESTS = [
    ("How does a brute force attack work?", ["t1110_brute_force.txt"]),
    ("How can an attacker guess someone's password?", ["t1110_brute_force.txt"]),
    ("Many failed logins followed by a success, what technique is this?", ["t1110_brute_force.txt"]),
    ("How do hackers steal passwords stored in a computer?", ["t1003_credential_dumping.txt"]),
    ("How do attackers extract password hashes from Windows memory?", ["t1003_credential_dumping.txt"]),
    ("How can I prevent malicious software from encrypting my files?", ["t1486_ransomware.txt"]),
    ("Attackers demand payment to unlock files, what is this?", ["t1486_ransomware.txt"]),
    ("How do attackers log in with stolen credentials?", ["t1078_valid_accounts.txt"]),
    ("How do attackers keep access after a reboot?", ["t1053_scheduled_task.txt"]),
    ("How do attackers abuse cron jobs?", ["t1053_scheduled_task.txt"]),
    ("How can someone create a hidden user account for persistence?", ["t1136_create_account.txt"]),
    ("A new admin account appeared on the server, what could that mean?", ["t1136_create_account.txt"]),
    ("How do phishing emails trick employees?", ["t1566_phishing.txt"]),
    ("How do attackers run PowerShell commands on a victim machine?", ["t1059_scripting_interpreter.txt"]),
    ("How do attackers move to other machines using RDP or SSH?", ["t1021_remote_services.txt"]),
    ("How is stolen data sent out of a network?", ["t1048_exfiltration.txt"]),
    ("What should I do first to contain an infected host?", ["incident_response_containment_playbook.txt"]),
    ("Should I isolate a compromised machine from the network?", ["incident_response_containment_playbook.txt"]),
]

METHOD_NAMES = ["retrieve", "search", "query", "get_top_k", "top_k", "find"]


def make_search_function():
    """Return a function search(question, k) -> list of results."""
    # Case 1: retrieval.py has a plain function
    if hasattr(retrieval, "retrieve"):
        return retrieval.retrieve

    # Case 2: retrieval.py has a Retriever class
    if hasattr(retrieval, "Retriever"):
        try:
            r = retrieval.Retriever()
        except TypeError as e:
            sys.exit(
                f"Could not create Retriever() with no arguments: {e}\n"
                "Paste the Retriever class from retrieval.py and I'll adjust eval.py."
            )
        for name in METHOD_NAMES:
            if hasattr(r, name):
                method = getattr(r, name)
                return lambda q, k: method(q, k)
        methods = [m for m in dir(r) if not m.startswith("_")]
        sys.exit(
            "Retriever has no method named one of "
            f"{METHOD_NAMES}.\nIt has: {methods}\n"
            "Tell me which one returns the top results."
        )

    sys.exit("retrieval.py has neither retrieve() nor Retriever. Paste it here.")


def get_source(result):
    """Pull the source file name out of one retrieval result."""
    if isinstance(result, (tuple, list)):
        result = result[0]
    if isinstance(result, dict):
        if "source" in result:
            return result["source"]
        if "chunk_id" in result:
            return result["chunk_id"].split("::")[0]
        if "chunk" in result:
            return get_source(result["chunk"])
    # objects (e.g. dataclasses) with attributes
    if hasattr(result, "source"):
        return result.source
    if hasattr(result, "chunk_id"):
        return result.chunk_id.split("::")[0]
    if isinstance(result, str) and "::" in result:
        return result.split("::")[0]
    raise ValueError(f"Don't know how to read the source from: {result!r}")


def evaluate(k=3):
    search = make_search_function()
    hits_at_1 = 0
    hits_at_k = 0
    reciprocal_ranks = []
    misses = []

    print(f"{'#':>2}  {'rank':>4}  question")
    print("-" * 70)

    for i, (question, expected) in enumerate(TESTS, start=1):
        results = search(question, k)
        sources = [get_source(r) for r in results]

        rank = next((pos for pos, s in enumerate(sources, start=1) if s in expected), None)

        if rank == 1:
            hits_at_1 += 1
        if rank is not None:
            hits_at_k += 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0.0)
            misses.append((question, expected, sources))

        print(f"{i:>2}  {str(rank) if rank else '-':>4}  {question}")

    n = len(TESTS)
    mrr = sum(reciprocal_ranks) / n

    print("\n" + "=" * 70)
    print(f"Questions:    {n}")
    print(f"Hit Rate@1:   {hits_at_1}/{n} = {hits_at_1 / n:.0%}")
    print(f"Hit Rate@{k}:   {hits_at_k}/{n} = {hits_at_k / n:.0%}")
    print(f"MRR@{k}:       {mrr:.3f}  (1.0 = always rank 1)")

    if misses:
        print("\nMisses (correct file not in top-k):")
        for q, exp, got in misses:
            print(f"- {q}")
            print(f"    expected: {exp}")
            print(f"    got:      {got}")
    else:
        print("\nNo misses.")


if __name__ == "__main__":
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    evaluate(k)
