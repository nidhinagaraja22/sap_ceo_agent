"""
Strategic recommendations and the CEO briefing.

Each recommendation has the shape the exam asks for: the recommendation itself, a priority,
the supporting evidence, the expected impact, and a risk assessment. A confidence score (from
confidence.py) is attached so every recommendation is grounded in evidence.

Run with:  python -m src.recommendations
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.retrieve import retrieve
from src.llm import ask_raw
from src.confidence import verify_claim
from config.sources import COMPANY

REC_QUERY = ("SAP strategic priorities: AI products, cloud growth, competition, "
             "partnerships, customer retention, risks")


def _parse_blocks(raw, keys):
    """Delimiter-agnostic block parser. A new item starts at the FIRST key line
    (keys[0]); subsequent key lines fill the same item. Works with '---' or blank-line
    separators (small models do both)."""
    items, cur = [], None
    first_key = keys[0].lower()
    for line in raw.splitlines():
        low = line.strip().lower()
        if low.startswith(first_key + ":"):
            if cur:
                items.append(cur)
            cur = {keys[0]: line.split(":", 1)[1].strip()}
        elif cur is not None:
            for k in keys[1:]:
                if low.startswith(k.lower() + ":"):
                    cur[k] = line.split(":", 1)[1].strip()
    if cur:
        items.append(cur)
    return items


def build_recommendations(n=3):
    hits = retrieve(REC_QUERY, k=10)
    evidence = "\n".join(
        f"[{i}] ({h['source_type']}) {h['title']}: {h['text'][:200]}"
        for i, h in enumerate(hits, 1)
    )
    prompt = (
        f"You are Chief Strategy Advisor to the CEO of {COMPANY}. Using ONLY the evidence, "
        f"give the top {n} strategic recommendations. Be decisive and specific.\n\n"
        f"EVIDENCE:\n{evidence}\n\n"
        "Reply ONLY in this format. Keep EACH field to ONE short sentence so you never "
        "skip a field. Repeat for each recommendation:\n"
        "RECOMMENDATION: <one clear action, one sentence>\n"
        "PRIORITY: <High|Medium|Low>\n"
        "IMPACT: <expected impact - revenue, market, or customer - one sentence>\n"
        "RISK: <risk level + type - financial, operational, or strategic - one sentence>\n"
        "EVIDENCE: <cite the [n] numbers>\n"
        "---"
    )
    raw = ask_raw(prompt, temperature=0)
    blocks = _parse_blocks(raw, ["RECOMMENDATION", "PRIORITY", "IMPACT", "RISK", "EVIDENCE"])

    recs = []
    for b in blocks:
        if not b.get("RECOMMENDATION"):
            continue
        conf = verify_claim(f"{COMPANY}: {b['RECOMMENDATION']}")   # both stages
        recs.append({
            "recommendation": b.get("RECOMMENDATION", ""),
            "priority": b.get("PRIORITY", "Medium"),
            "expected_impact": b.get("IMPACT", ""),
            "risk": b.get("RISK", ""),
            "valid": conf["label"] != "REJECTED",
            "confidence": conf["confidence"],
            "confidence_label": conf["label"],
            "sources": conf["source_types"],
            "citations": conf["evidence"],     # supporting chunks w/ url
        })
    return recs


def ceo_briefing(intelligence, sentiment, tensions):
    """Dashboard Section 7 — exec summary: What happened? Why matter? What next?"""
    opps = "; ".join(o["title"] for o in intelligence.get("opportunities", [])[:3])
    risks = "; ".join(r["title"] for r in intelligence.get("risks", [])[:3])
    tens = "; ".join(t["topic"] for t in tensions[:2])
    net = sentiment["summary"]["net"]
    prompt = (
        f"You are briefing the CEO of {COMPANY}. Write a SHORT executive summary in three "
        "labelled parts. Be concrete.\n"
        f"Key opportunities: {opps}\nKey risks: {risks}\n"
        f"Strategic tensions: {tens}\nMarket sentiment (net, -1..+1): {net}\n\n"
        "Format:\n"
        "WHAT HAPPENED: <2 sentences>\n"
        "WHY IT MATTERS: <2 sentences>\n"
        "WHAT TO DO NEXT: <2 sentences>"
    )
    return ask_raw(prompt, temperature=0.2).strip()


if __name__ == "__main__":
    recs = build_recommendations()
    print(f"\n{len(recs)} STRATEGIC RECOMMENDATIONS:\n")
    for r in recs:
        print(f"• [{r['priority']}] {r['recommendation']}")
        print(f"    impact : {r['expected_impact']}")
        print(f"    risk   : {r['risk']}")
        print(f"    conf   : {r['confidence_label']} ({r['confidence']})  sources: {', '.join(r['sources'])}")
        print()
