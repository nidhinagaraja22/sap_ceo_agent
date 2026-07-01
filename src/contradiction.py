"""
Strategic tension / contradiction detector.

Most agents just summarise. This one looks for places where the sources disagree, the kind
of conflicting signal a CEO has to reconcile, such as an upbeat press release against more
critical customer or analyst views.

A note on the design. An earlier version tried to pair chunks by opposite keyword polarity
plus cosine, but that fought the embedder. bge rates almost anything SAP-related around 0.6
to 0.77, so it could not separate genuinely opposing pairs from chunks that just happen to be
about the same company, and real paired contradictions are rare anyway. The version here is
more reliable: retrieve a topic's evidence (from mixed sources), let the LLM read the whole
set, and have it either report a real tension with citations or say there is none. Retrieval
narrows things to a topic cheaply, and the LLM does the judging.

Run with:  python -m src.contradiction
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.retrieve import retrieve
from config.sources import COMPANY
from config.settings import TOP_K

# strategic topics to scan for tension
TOPICS = [
    "SAP cloud growth and financial outlook",
    "SAP API access policy and developer ecosystem",
    "SAP AI strategy Joule and customer adoption",
    "SAP S/4HANA migration and customer satisfaction",
    "SAP competition from Oracle and Salesforce",
    "SAP workforce restructuring and layoffs",
]


def _format_evidence(hits):
    out = []
    for i, h in enumerate(hits, 1):
        out.append(f"[{i}] ({h['source_type']}) {h['title']}: {h['text'][:220]}")
    return "\n".join(out)


def extract_tension(topic, k=TOP_K):
    """Retrieve a topic's evidence, let the LLM find a genuine tension (or NONE)."""
    hits = retrieve(topic, k=k)
    # cross-source is the whole point (official PR vs customer/analyst reality);
    # a single-source evidence set cannot be a genuine inter-source tension.
    if len({h["source_type"] for h in hits}) < 2:
        return None
    from src.llm import ask_raw  # lazy so import works without Ollama

    evidence = _format_evidence(hits)
    prompt = (
        f"You analyze strategic signals for the CEO of {COMPANY}.\n"
        f"Below is evidence on: {topic}\n\n{evidence}\n\n"
        "Is there a GENUINE strategic TENSION here — a positive signal from one source "
        "that conflicts with a negative/critical signal from another, that the CEO must "
        "reconcile? Two unrelated facts, or all-positive news, are NOT a tension.\n"
        "Reply in EXACTLY this format:\n"
        "VERDICT: TENSION  (or)  VERDICT: NONE\n"
        "POSITIVE: <positive signal> [cite n]\n"
        "NEGATIVE: <opposing signal> [cite n]\n"
        "TENSION: <one sentence naming the conflict>"
    )
    out = ask_raw(prompt).strip()
    low = out.lower()
    has_tension = ("verdict: tension" in low or "verdict:tension" in low)
    if not has_tension or "verdict: none" in low:
        return None
    return {
        "topic": topic,
        "report": out,
        "sources": sorted({h["source_type"] for h in hits}),
        "evidence": [
            {"n": i, "source_type": h["source_type"], "title": h["title"], "url": h["url"]}
            for i, h in enumerate(hits, 1)
        ],
    }


def scan_tensions(topics=None):
    """Scan all strategic topics, return confirmed tensions."""
    topics = topics or TOPICS
    found = []
    for t in topics:
        res = extract_tension(t)
        if res:
            found.append(res)
    return found


if __name__ == "__main__":
    tensions = scan_tensions()
    print(f"\n{len(tensions)} strategic tension(s) found:\n")
    for t in tensions:
        print(f"=== {t['topic']}  (sources: {', '.join(t['sources'])}) ===")
        print(t["report"])
        print()
