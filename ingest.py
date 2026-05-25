"""Download IRS publications listed in pubs.json and save as plain text.

Strategy: fetch the HTML version from irs.gov, strip nav/script/style noise,
write the remaining text to corpus/<pub_id>.txt.

If the HTML version returns too little text (some pubs are PDF-only or have a
landing page rather than full content), fall back manually:
  1. Download the PDF from https://www.irs.gov/pub/irs-pdf/<pub_id>.pdf
  2. Convert with `pdftotext <pub_id>.pdf corpus/<pub_id>.txt`
  3. Re-run the agent — no code change needed.
"""
import json
import re
import sys
from pathlib import Path

import requests
from bs4 import BeautifulSoup

PUBS_PATH = Path(__file__).parent / "pubs.json"
CORPUS_DIR = Path(__file__).parent / "corpus"
USER_AGENT = "Mozilla/5.0 (interview-prep) agent-irs-pubs/0.1"
MIN_USEFUL_CHARS = 2000


def fetch_html(url: str) -> str:
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    r.raise_for_status()
    return r.text


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript"]):
        tag.decompose()
    text = soup.get_text("\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def ingest_one(pub: dict) -> bool:
    CORPUS_DIR.mkdir(exist_ok=True)
    out = CORPUS_DIR / f"{pub['id']}.txt"
    if out.exists() and out.stat().st_size > MIN_USEFUL_CHARS:
        print(f"  [skip] {pub['id']} already ingested ({out.stat().st_size} bytes)")
        return True
    try:
        html = fetch_html(pub["html_url"])
        text = html_to_text(html)
        if len(text) < MIN_USEFUL_CHARS:
            print(
                f"  [warn] {pub['id']}: only {len(text)} chars from HTML — "
                f"consider PDF fallback (see ingest.py docstring)"
            )
        out.write_text(text, encoding="utf-8")
        print(f"  [ok]   {pub['id']}: {len(text)} chars -> {out.name}")
        return True
    except Exception as e:
        print(f"  [err]  {pub['id']}: {type(e).__name__}: {e}")
        return False


def main():
    pubs = json.loads(PUBS_PATH.read_text())
    print(f"Ingesting {len(pubs)} publications into {CORPUS_DIR}/")
    ok = sum(ingest_one(p) for p in pubs)
    print(f"\nDone: {ok}/{len(pubs)} succeeded")
    if ok < len(pubs):
        print("Manually inspect any failures. Agent will work with whatever ingested cleanly.")
        sys.exit(1)


if __name__ == "__main__":
    main()
