"""Claude tool-use agent over IRS publications.

Loop:
  user question
    -> Claude decides whether to call a tool or respond
    -> if tool_use: execute, append result, repeat
    -> if end_turn: return final answer

Transcripts are written to transcripts/<timestamp>.md as a demo artifact.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

from tools import TOOLS, execute_tool

load_dotenv()

MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 4096
MAX_ITERATIONS = 12  # safety cap on the agent loop

SYSTEM_PROMPT = """You are a research assistant that answers tax questions using IRS publications.

You have two tools:
- list_publications: see which IRS publications are available
- search_publication: search inside a specific publication

Workflow:
1. Call list_publications to pick the most relevant publication for the user's question.
2. Call search_publication with that pub_id and a focused query.
3. If the first publication does not contain the answer, try another one.
4. You may call the tools multiple times with refined queries.
5. Answer the user, citing every claim with the [pub_id#passage_id] tags from search results.

Rules:
- Do not invent citations. Only cite tags that appeared in actual search results.
- If you cannot find an answer in the available publications, say so explicitly rather than guessing.
- Prefer specific, factual claims over generalities.
"""


def run_agent(user_question: str, transcript_path: Path | None = None) -> str:
    client = Anthropic()
    messages: list[dict] = [{"role": "user", "content": user_question}]
    transcript_lines = [f"# Transcript\n\n**Question:** {user_question}\n"]
    final_text = ""

    for step in range(1, MAX_ITERATIONS + 1):
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        # Log model output (text + tool calls) to the transcript.
        for block in response.content:
            if block.type == "text" and block.text.strip():
                transcript_lines.append(
                    f"\n## Step {step}: model text\n\n{block.text}\n"
                )
            elif block.type == "tool_use":
                transcript_lines.append(
                    f"\n## Step {step}: tool call\n\n"
                    f"**Tool:** `{block.name}`\n\n"
                    f"**Input:** `{json.dumps(block.input)}`\n"
                )

        if response.stop_reason == "end_turn":
            final_text = "".join(
                b.text for b in response.content if b.type == "text"
            )
            break

        if response.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": response.content})
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                try:
                    result = execute_tool(block.name, block.input)
                except Exception as e:  # surface failures to the model
                    result = f"TOOL_ERROR: {type(e).__name__}: {e}"
                transcript_lines.append(
                    f"\n## Step {step}: tool result\n\n```\n{result[:2000]}\n```\n"
                )
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    }
                )
            messages.append({"role": "user", "content": tool_results})
            continue

        # Unexpected stop reason — bail rather than loop forever.
        transcript_lines.append(
            f"\n## Step {step}: unexpected stop_reason: {response.stop_reason}\n"
        )
        break
    else:
        transcript_lines.append(
            f"\n## Hit MAX_ITERATIONS ({MAX_ITERATIONS}) without end_turn — bailing.\n"
        )

    transcript_lines.append(f"\n## Final answer\n\n{final_text or '(no final text)'}\n")

    if transcript_path:
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        transcript_path.write_text("\n".join(transcript_lines))

    return final_text


def main():
    if len(sys.argv) < 2:
        print("Usage: python agent.py 'your tax question here'")
        sys.exit(1)

    question = sys.argv[1]
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    transcript_path = Path("transcripts") / f"{timestamp}.md"

    answer = run_agent(question, transcript_path)
    print("\n=== Answer ===\n")
    print(answer if answer else "(agent returned no text)")
    print(f"\n(transcript: {transcript_path})")


if __name__ == "__main__":
    main()
