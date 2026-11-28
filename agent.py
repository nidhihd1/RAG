"""Phase 3: an agent that answers security questions using the MCP server's tools.

Setup:
    pip install anthropic "mcp<2"
    PowerShell:  $env:ANTHROPIC_API_KEY="your-key-here"

Usage:
    python agent.py "How do attackers guess passwords?"   # one question
    python agent.py                                       # interactive mode

How it works (the agent loop):
    1. Start server.py as a subprocess and connect to it as an MCP client.
    2. Ask the server which tools it has.
    3. Send the question + tool list to the LLM.
    4. If the LLM asks for a tool, run it through MCP and send the result back.
    5. Repeat until the LLM writes a final answer (or we hit MAX_STEPS).
"""

import asyncio
import json
import os
import sys
from pathlib import Path

from anthropic import AsyncAnthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MODEL = os.environ.get("AGENT_MODEL", "claude-sonnet-5-5")  # e.g. claude-haiku-5-5 is cheaper
MAX_STEPS = 6  # guardrail: the loop can never run forever

SYSTEM_PROMPT = """You are a security analyst assistant.
Use the search_playbooks tool to look things up before answering questions about
attack techniques, detection, mitigation or incident response.

Rules:
- Ground every claim in tool results. Do not add facts from memory that the
  results do not support.
- Cite the source file name (for example t1110_brute_force.txt) for each point.
- If the results do not contain the answer, say so plainly instead of guessing.
- You may search more than once with different queries if the first results are weak."""

SERVER_PATH = Path(__file__).parent / "server.py"


def to_anthropic_tools(mcp_tools):
    """Convert MCP tool definitions into the format the Anthropic API expects."""
    return [
        {
            "name": t.name,
            "description": t.description or "",
            "input_schema": t.inputSchema,
        }
        for t in mcp_tools
    ]


def result_text(result):
    """Join the text parts of an MCP tool result into one string."""
    parts = [c.text for c in result.content if getattr(c, "type", "") == "text"]
    return "\n".join(parts)


async def ask(question, session, tools, llm):
    """Run the agent loop for one question. Returns (answer, tool_calls)."""
    messages = [{"role": "user", "content": question}]
    tool_calls = []  # kept so we can evaluate tool selection later

    for step in range(1, MAX_STEPS + 1):
        response = await llm.messages.create(
            model=MODEL,
            max_tokens=1500,
            system=SYSTEM_PROMPT,
            tools=tools,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})

        # No tool requested -> the model has written its final answer.
        if response.stop_reason != "tool_use":
            answer = "".join(b.text for b in response.content if b.type == "text")
            return answer, tool_calls

        # Otherwise run every tool the model asked for and send results back.
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"  [step {step}] tool call: {block.name}({json.dumps(block.input)})")
            tool_calls.append({"name": block.name, "arguments": block.input})
            try:
                result = await session.call_tool(block.name, block.input)
                content, is_error = result_text(result), bool(result.isError)
            except Exception as e:  # a failing tool should not crash the agent
                content, is_error = f"Tool failed: {e}", True
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": content,
                "is_error": is_error,
            })
        messages.append({"role": "user", "content": tool_results})

    return f"Stopped after {MAX_STEPS} steps without a final answer.", tool_calls


async def main():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. In PowerShell:\n"
                 '  $env:ANTHROPIC_API_KEY="your-key-here"')

    llm = AsyncAnthropic()
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_PATH)])

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = to_anthropic_tools((await session.list_tools()).tools)
            print(f"Connected. Tools available: {[t['name'] for t in tools]}\n")

            if len(sys.argv) > 1:
                questions = [" ".join(sys.argv[1:])]
            else:
                questions = None  # interactive mode

            while True:
                if questions is not None:
                    if not questions:
                        break
                    q = questions.pop(0)
                else:
                    q = input("Question (blank to quit): ").strip()
                    if not q:
                        break
                print(f"Q: {q}")
                answer, calls = await ask(q, session, tools, llm)
                print(f"\nA: {answer}\n")
                print(f"(tool calls made: {len(calls)})\n")


if __name__ == "__main__":
    asyncio.run(main())
