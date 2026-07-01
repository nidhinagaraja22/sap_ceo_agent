"""
Strategic intelligence engine.

Pulls structured opportunities, risks, and trends out of the knowledge base. Each item is
backed by evidence and carries a confidence score, reusing the guard from confidence.py.

For each category the flow is the same: retrieve the evidence, have the LLM extract items in
a strict format, parse them, then attach the confidence score and citations.

The format is plain "KEY: value" lines rather than JSON. Small models like phi4-mini tend to
break JSON but follow simple key-value lines reliably.

Run with:  python -m src.intelligence
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.retrieve import retrieve
from src.llm import ask_raw
from src.confidence import score_claim
from config.sources import COMPANY
from config.settings import TOP_K

# category -> (retrieval query, the "level" label the LLM should assign)
CATEGORIES = {
    "opportunities": (
        "SAP growth opportunities: new markets, partnerships, AI products, cloud expansion",
        "impact"),
    "risks": (
        "SAP risks and threats: competition, regulation, security, layoffs, customer pushback",
        "severity"),
    "trends": (
        "SAP technology trends, AI adoption, customer behaviour shifts, industry developments",
        "trend strength"),
}


def _parse_items(raw):
    """Parse the LLM's 'TITLE: .. / LEVEL: .. / EVIDENCE: ..' items.
    Delimiter-agnostic: a NEW item starts at every 'TITLE:' line, so it works whether
    the model separates items with '---' or just blank lines (small models do both)."""
    items = []
    cur = None

    def flush():
        if cur and cur.get("title"):
            items.append({
                "title": cur["title"],
                "level": cur.get("level") or "Medium",
                "evidence_ref": cur.get("evidence_ref") or "",
            })

    for line in raw.splitlines():
        low = line.strip().lower()
        if low.startswith("title:"):
            flush()
            cur = {"title": line.split(":", 1)[1].strip()}
        elif cur is not None and low.startswith("level:"):
            cur["level"] = line.split(":", 1)[1].strip()
        elif cur is not None and low.startswith("evidence:"):
            cur["evidence_ref"] = line.split(":", 1)[1].strip()
    flush()
    return items


def extract_category(name, query, level_label, k=TOP_K):
    hits = retrieve(query, k=k)
    evidence = "\n".join(
        f"[{i}] ({h['source_type']}) {h['title']}: {h['text'][:200]}"
        for i, h in enumerate(hits, 1)
    )
    prompt = (
        f"You are a strategy analyst for {COMPANY}. From the EVIDENCE below, extract the "
        f"top 3 {name}. For each, rate its {level_label} as High, Medium, or Low.\n\n"
        f"EVIDENCE:\n{evidence}\n\n"
        "Reply ONLY in this exact format, 3 items separated by a line with ---:\n"
        "TITLE: <short title>\n"
        "LEVEL: <High|Medium|Low>\n"
        "EVIDENCE: <cite the [n] numbers used>\n"
        "---"
    )
    raw = ask_raw(prompt, temperature=0)   # deterministic format for reliable parsing
    items = _parse_items(raw)

    # attach evidence-grounded confidence (reuse #3) to each item.
    # Enrich the query with company + category so terse titles ("Legal Disputes")
    # still retrieve their supporting chunks instead of being wrongly rejected.
    for it in items:
        conf = score_claim(f"{COMPANY} {name}: {it['title']}")
        it["category"] = name
        it["confidence"] = conf["confidence"]
        it["confidence_label"] = conf["label"]
        it["sources"] = conf["source_types"]
        it["citations"] = conf["evidence"]      # top supporting chunks w/ url
    return items


def build_intelligence():
    """Full engine: extract all three categories."""
    result = {}
    for name, (query, level_label) in CATEGORIES.items():
        result[name] = extract_category(name, query, level_label)
    return result


if __name__ == "__main__":
    intel = build_intelligence()
    for cat, items in intel.items():
        print(f"\n===== {cat.upper()} =====")
        for it in items:
            print(f"  • [{it['level']:6s}] {it['title']}")
            print(f"      confidence: {it['confidence_label']} ({it['confidence']})  "
                  f"sources: {', '.join(it['sources']) or 'none'}")
