"""
Strategic AI Agent — the explicit agent layer on top of the RAG tools.

This is what makes the project an agent and not just an LLM call. Given a GOAL, the agent
runs a fixed, visible workflow and records every step in a trace:

    GOAL -> PLAN -> RETRIEVE -> ANALYZE -> DECIDE -> RECOMMEND -> VALIDATE

  PLAN       the LLM turns the goal into a short ordered plan, before doing anything else
  DECIDE     the LLM decides which tool to use (knowledge base or live web)
  RETRIEVE   gather evidence with that tool
  ANALYZE    pull opportunities, risks, and trends out of the evidence
  RECOMMEND  turn the analysis into concrete recommendations
  VALIDATE   check every recommendation against the evidence and drop unsupported ones

Tools the agent uses beyond the LLM itself:
  - retrieve()      semantic search over ChromaDB
  - web_search()    live DuckDuckGo search
  - verify_claim()  the evidence-grounded validation guard (cosine + LLM entailment)

Run:  python -m src.agent "Decide what SAP should prioritise in AI next quarter"
"""

import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.retrieve import retrieve
from src.llm import ask_raw
from src.agentic_rag import route, web_search
from src.recommendations import _parse_blocks
from src.confidence import verify_claim
from config.sources import COMPANY
from config.settings import TOP_K


def _format_evidence(hits):
    return "\n".join(
        f"[{i}] ({h['source_type']}) {h['title']}: {h['text'][:240]}"
        for i, h in enumerate(hits, 1)
    )


# ---- STEP 1: PLAN ----
def make_plan(goal):
    """Planning before execution: the LLM lays out the steps it will take."""
    prompt = (
        f"You are a strategic AI agent advising the CEO of {COMPANY}.\n"
        f"GOAL: {goal}\n\n"
        "Write a short ordered plan (3 to 5 steps) describing how you will reach this goal "
        "using evidence retrieval and analysis. Reply with one step per line, numbered."
    )
    raw = ask_raw(prompt, temperature=0)
    steps = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        # strip common list prefixes: "1.", "1)", "-", "*", "Step 1:"
        line = re.sub(r"^(step\s*\d+\s*[:.)-]?|\d+[.)]|[-*])\s*", "", line, flags=re.I).strip()
        if line:
            steps.append(line)
    return steps or [raw.strip()]


# ---- STEP 3: ANALYZE ----
def analyze(goal, hits):
    """Analysis of opportunities, risks, and trends, grounded in the retrieved evidence."""
    prompt = (
        f"You are a strategy analyst for {COMPANY}. Using ONLY the evidence below, and with "
        f"the goal '{goal}' in mind, extract the key signals.\n\n"
        f"EVIDENCE:\n{_format_evidence(hits)}\n\n"
        "Reply with short lines, each starting with one of these labels:\n"
        "OPPORTUNITY: <...>\nRISK: <...>\nTREND: <...>\n"
        "Give two of each at most."
    )
    raw = ask_raw(prompt, temperature=0)
    out = {"opportunities": [], "risks": [], "trends": []}
    for line in raw.splitlines():
        low = line.strip().lower()
        if low.startswith("opportunity:"):
            out["opportunities"].append(line.split(":", 1)[1].strip())
        elif low.startswith("risk:"):
            out["risks"].append(line.split(":", 1)[1].strip())
        elif low.startswith("trend:"):
            out["trends"].append(line.split(":", 1)[1].strip())
    return out


# ---- STEP 4: RECOMMEND ----
def recommend(goal, hits, analysis):
    """Turn the analysis into concrete recommendations in a fixed format."""
    summary = (
        "Opportunities: " + "; ".join(analysis["opportunities"]) + "\n"
        "Risks: " + "; ".join(analysis["risks"]) + "\n"
        "Trends: " + "; ".join(analysis["trends"])
    )
    prompt = (
        f"You are Chief Strategy Advisor to the CEO of {COMPANY}. The goal is: {goal}\n"
        f"Here is the analysis so far:\n{summary}\n\n"
        f"EVIDENCE:\n{_format_evidence(hits)}\n\n"
        "Give the top 2 recommendations. Keep each field to ONE short sentence. "
        "Reply only in this format, repeated for each recommendation:\n"
        "RECOMMENDATION: <one clear action>\n"
        "PRIORITY: <High|Medium|Low>\n"
        "IMPACT: <expected impact in one sentence>\n"
        "RISK: <main risk in one sentence>\n"
        "EVIDENCE: <cite the [n] numbers>\n"
        "---"
    )
    raw = ask_raw(prompt, temperature=0)
    return _parse_blocks(raw, ["RECOMMENDATION", "PRIORITY", "IMPACT", "RISK", "EVIDENCE"])


# ---- STEP 5: VALIDATE ----
def validate(recommendations, hits=None):
    """Validate each recommendation against the evidence BEFORE presenting it.
    Uses the two-stage guard (cosine gate + LLM entailment). Unsupported ones are
    flagged as rejected.

    If the agent used live web search, the check runs against those web results. The stored
    knowledge base may be older than the news the recommendation is based on."""
    used_web = any(h["source_type"] == "live_web" for h in hits or [])
    evidence = hits if used_web else None      # None = search the knowledge base
    validated = []
    for b in recommendations:
        text = b.get("RECOMMENDATION", "")
        if not text:
            continue
        check = verify_claim(f"{COMPANY}: {text}", hits=evidence)
        validated.append({
            "recommendation": text,
            "priority": b.get("PRIORITY", "Medium"),
            "impact": b.get("IMPACT", ""),
            "risk": b.get("RISK", ""),
            "valid": check["label"] != "REJECTED",
            "confidence": check["confidence"],
            "confidence_label": check["label"],
            "sources": check.get("source_types", []),
            "verdict": check.get("llm_verdict", check.get("reason", "")),
        })
    return validated


# ---- THE AGENT LOOP ----
def run_agent(goal, k=TOP_K, verbose=True):
    trace = []

    def log(step, detail):
        trace.append({"step": step, "detail": detail})
        if verbose:
            print(f"  [{step}] {detail}")

    # 1. PLAN before doing anything
    plan = make_plan(goal)
    log("PLAN", f"{len(plan)} steps")

    # 2. DECIDE which tool to use (autonomous decision)
    tool = route(goal)
    log("DECIDE", f"tool = {tool.upper()}")

    # 3. RETRIEVE evidence with that tool
    if tool == "web":
        hits = web_search(goal) or retrieve(goal, k=k)
        log("RETRIEVE", f"live web -> {len(hits)} pieces of evidence")
    else:
        hits = retrieve(goal, k=k)
        log("RETRIEVE", f"knowledge base -> {len(hits)} pieces of evidence")

    # 4. ANALYZE the evidence
    analysis = analyze(goal, hits)
    log("ANALYZE", f"{len(analysis['opportunities'])} opportunities, "
                    f"{len(analysis['risks'])} risks, {len(analysis['trends'])} trends")

    # 5. RECOMMEND
    raw_recs = recommend(goal, hits, analysis)
    log("RECOMMEND", f"{len(raw_recs)} draft recommendation(s)")

    # 6. VALIDATE before presenting
    recommendations = validate(raw_recs, hits)
    n_valid = sum(1 for r in recommendations if r["valid"])
    log("VALIDATE", f"{n_valid}/{len(recommendations)} passed the evidence check")

    return {
        "goal": goal,
        "plan": plan,
        "tool": tool,
        "analysis": analysis,
        "recommendations": recommendations,
        "trace": trace,
        "evidence": [
            {"n": i, "source_type": h["source_type"], "title": h["title"], "url": h["url"]}
            for i, h in enumerate(hits, 1)
        ],
    }


if __name__ == "__main__":
    goal = sys.argv[1] if len(sys.argv) > 1 else \
        "Decide what SAP should prioritise in AI over the next quarter"
    print(f"\nGOAL: {goal}\n--- AGENT WORKFLOW ---")
    res = run_agent(goal)

    print("\n--- PLAN ---")
    for i, s in enumerate(res["plan"], 1):
        print(f"  {i}. {s}")

    print("\n--- ANALYSIS ---")
    for cat, items in res["analysis"].items():
        print(f"  {cat}: {', '.join(items) or '-'}")

    print("\n--- VALIDATED RECOMMENDATIONS ---")
    for r in res["recommendations"]:
        mark = "VALID" if r["valid"] else "REJECTED"
        print(f"  [{mark}] ({r['priority']}) {r['recommendation']}")
        print(f"      impact: {r['impact']}")
        print(f"      confidence: {r['confidence_label']} ({r['confidence']})")
