"""Tool implementations and schemas for the IRS-pubs agent.

Two tools by design:
  - list_publications: returns the catalog so the agent can pick a pub
  - search_publication: BM25 search inside one pub the agent has chosen

The two-tool split is what makes this agentic rather than vanilla RAG. The
agent has to plan (which pub?) before it acts (search inside it).
"""
import json
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

PUBS_PATH = Path(__file__).parent / "pubs.json"
CORPUS_DIR = Path(__file__).parent / "corpus"


TOOLS = [
    {
        "name": "list_publications",
        "description": (
            "List the IRS publications available to search. Returns each "
            "publication's ID (e.g. 'p17'), title, and a one-line description. "
            "Call this first to pick which publication is most relevant to the "
            "user's question. You may call it again later if you need to "
            "reconsider the source."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "search_publication",
        "description": (
            "Search inside a single IRS publication for passages relevant to a "
            "query. Returns top-matching passages, each prefixed with a "
            "citation tag like [p17#42]. Use after list_publications to pick "
            "the right pub_id. You may call this multiple times with refined "
            "queries or different pub_ids."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pub_id": {
                    "type": "string",
                    "description": (
                        "Publication ID, e.g. 'p17' or 'p502'. Must match an "
                        "ID returned by list_publications."
                    ),
                },
                "query": {
                    "type": "string",
                    "description": (
                        "Search query — keywords or a short phrase describing "
                        "what to find. BM25 ranking, so prefer specific nouns "
                        "over filler words."
                    ),
                },
                "top_k": {
                    "type": "integer",
                    "description": "How many top passages to return. Defaults to 5.",
                },
            },
            "required": ["pub_id", "query"],
        },
    },
]


def _load_pubs() -> list[dict[str, Any]]:
    return json.loads(PUBS_PATH.read_text())


def _load_corpus(pub_id: str) -> list[str]:
    """Return a list of passage strings for the given publication.

    Naive paragraph-level chunking. Replace with a smarter splitter in v2 if
    retrieval recall is a problem.
    """
    path = CORPUS_DIR / f"{pub_id}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"Corpus file missing: {path}. Run `python ingest.py` first."
        )
    text = path.read_text(errors="ignore")
    passages = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 100]
    return passages


def _bm25_search(passages: list[str], query: str, top_k: int) -> list[tuple[int, str]]:
    tokenized = [p.lower().split() for p in passages]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(query.lower().split())
    ranked = sorted(enumerate(scores), key=lambda x: -x[1])[:top_k]
    return [(idx, passages[idx]) for idx, _ in ranked]


def list_publications() -> str:
    pubs = _load_pubs()
    lines = ["Available IRS publications:"]
    for p in pubs:
        lines.append(f"- {p['id']}: {p['title']} — {p['description']}")
    return "\n".join(lines)


def search_publication(pub_id: str, query: str, top_k: int = 5) -> str:
    try:
        passages = _load_corpus(pub_id)
    except FileNotFoundError as e:
        return str(e)
    if not passages:
        return f"No indexable passages found for {pub_id}."
    results = _bm25_search(passages, query, top_k)
    lines = [f"Top {len(results)} passages from {pub_id} for query: {query!r}"]
    for idx, passage in results:
        snippet = passage[:800]
        lines.append(f"\n[{pub_id}#{idx}]\n{snippet}")
    return "\n".join(lines)


def execute_tool(name: str, args: dict) -> str:
    if name == "list_publications":
        return list_publications()
    if name == "search_publication":
        return search_publication(
            pub_id=args["pub_id"],
            query=args["query"],
            top_k=args.get("top_k", 5),
        )
    return f"Unknown tool: {name}"
