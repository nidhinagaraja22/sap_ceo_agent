"""
Measures how well the validation guard separates supported claims from unsupported ones.

eval/claims.json holds 30 labelled claims: 15 that the Wikipedia pages in the knowledge
base support and 15 that they do not. Most of the unsupported ones are near misses, such as
the right company with the wrong year, because those are the ones cosine similarity cannot
catch.

Each claim is scored twice, so the effect of the second stage is visible:
  stage 1 only   cosine similarity threshold      (score_claim)
  both stages    cosine threshold + LLM check     (verify_claim)

Run with:  python -m src.evaluate      -> eval/results.json
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.settings import (
    LLM_PROVIDER, HF_MODEL, OLLAMA_MODEL, EMBED_MODEL, REL_THRESHOLD, STRONG_THRESHOLD,
)
from src.confidence import score_claim, verify_claim
from src.embed import get_collection

ROOT = Path(__file__).resolve().parent.parent
CLAIMS = ROOT / "eval" / "claims.json"
OUT = ROOT / "eval" / "results.json"

# Wikipedia can redirect "SAP SE" to "SAP", so either title counts as that page
PAGE_ALIASES = {"SAP SE": {"SAP SE", "SAP"}}


def missing_pages(claims):
    """The labels only hold if the pages they were written from are in the knowledge base."""
    metas = get_collection().get(where={"source_type": "wikipedia"},
                                 include=["metadatas"])["metadatas"]
    titles = {m["title"] for m in metas}
    needed = sorted({c["page"] for c in claims})
    return [p for p in needed if not (PAGE_ALIASES.get(p, {p}) & titles)]


def summarise(rows, key):
    """key = the accept/reject column to score against the labels."""
    good = [r for r in rows if r["supported"]]
    bad = [r for r in rows if not r["supported"]]
    kept = sum(r[key] for r in good)
    caught = sum(not r[key] for r in bad)
    return {
        "correct": kept + caught, "total": len(rows),
        "accuracy": round((kept + caught) / len(rows), 3),
        "supported_accepted": kept, "supported_total": len(good),
        "unsupported_rejected": caught, "unsupported_total": len(bad),
    }


def evaluate(claims):
    rows = []
    for i, c in enumerate(claims, 1):
        s1 = score_claim(c["claim"])
        s2 = verify_claim(c["claim"])
        rows.append({
            **c,
            "stage1_accepts": s1["label"] != "REJECTED",
            "both_accept": s2["label"] != "REJECTED",
            "verdict": s2.get("llm_verdict", s2["reason"]),
        })
        print(f"  {i:2d}/{len(claims)}  {c['claim'][:70]}")
    return rows


def main():
    claims = json.loads(CLAIMS.read_text(encoding="utf-8"))
    missing = missing_pages(claims)
    if missing:
        print(f"ERROR these Wikipedia pages are not in the knowledge base: {', '.join(missing)}")
        print("Re-run collect, preprocess and embed, then try again.")
        return 1

    print(f"checking {len(claims)} labelled claims...")
    rows = evaluate(claims)
    stage1, both = summarise(rows, "stage1_accepts"), summarise(rows, "both_accept")

    print("\n===== VALIDATION ACCURACY =====")
    for name, m in (("similarity only", stage1), ("both stages", both)):
        print(f"  {name:16s}: {m['correct']}/{m['total']} correct ({m['accuracy']:.0%})  |  "
              f"unsupported rejected {m['unsupported_rejected']}/{m['unsupported_total']}  |  "
              f"supported accepted {m['supported_accepted']}/{m['supported_total']}")

    wrong = [r for r in rows if r["both_accept"] != r["supported"]]
    if wrong:
        print("\n  mistakes (both stages):")
        for r in wrong:
            print(f"   - {'accepted' if r['both_accept'] else 'rejected'}: {r['claim']}")

    OUT.write_text(json.dumps({
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "llm": OLLAMA_MODEL if LLM_PROVIDER == "ollama" else HF_MODEL,
        "embedding_model": EMBED_MODEL,
        "thresholds": {"relevance": REL_THRESHOLD, "strong": STRONG_THRESHOLD},
        "similarity_only": stage1,
        "both_stages": both,
        "claims": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  saved -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
