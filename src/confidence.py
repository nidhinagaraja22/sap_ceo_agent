"""
Evidence-grounded confidence score. This is the anti-hallucination guard.

A claim is only as good as the evidence behind it. We retrieve the supporting chunks and
score confidence from three signals:

  1. support: how many chunks clear the relevance threshold (more is stronger)
  2. diversity: how many distinct source types back it, from 1 to 3 (cross-source is stronger)
  3. relevance: the average similarity of the supporting chunks (closer is stronger)

If no chunk clears the threshold the confidence is 0 and the claim is rejected, so the agent
cannot make a claim it has no evidence for. No evidence, no recommendation.

Run with:  python -m src.confidence
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.retrieve import retrieve, score_hits

# The gate works in two stages.
# Stage 1 is a cheap cosine pre-filter. A chunk only counts as support if it clears
# REL_THRESHOLD, and at least one chunk has to clear STRONG_THRESHOLD or the claim is
# rejected. This catches claims that are on-topic but false: "SAP makes electric cars"
# scores around 0.62 against the SAP wiki page, but no chunk strongly supports it.
# Stage 2 is an LLM entailment check that confirms the evidence really supports the claim
# rather than just sharing some words. Cosine can't tell the difference, so the LLM fills
# that gap.
from config.settings import REL_THRESHOLD, STRONG_THRESHOLD, TOP_K, CHUNK_SIZE

# weights (sum = 1.0)
W_SUPPORT = 0.4
W_DIVERSITY = 0.35
W_RELEVANCE = 0.25


def score_claim(claim, k=TOP_K, hits=None):
    """Stage 1. By default the claim is checked against the knowledge base. Pass `hits` to
    check it against evidence already collected, such as live web results."""
    hits = retrieve(claim, k=k) if hits is None else score_hits(claim, hits)[:k]
    supporting = [h for h in hits if h["score"] >= REL_THRESHOLD]
    top_score = max((h["score"] for h in hits), default=0.0)

    # GATE: need supporting chunks AND one strong chunk, else reject as unsupported
    if not supporting or top_score < STRONG_THRESHOLD:
        return {
            "claim": claim,
            "confidence": 0.0,
            "label": "REJECTED",
            "reason": f"no strongly-supporting evidence (best match {top_score:.2f} < {STRONG_THRESHOLD})",
            "n_support": len(supporting),
            "source_types": [],
            "evidence": [],
        }

    # 1. support: saturates at 5 chunks
    n = len(supporting)
    support_score = min(n, 5) / 5.0

    # 2. diversity: distinct source types out of 3 possible
    src_types = sorted({h["source_type"] for h in supporting})
    diversity_score = len(src_types) / 3.0

    # 3. relevance: mean similarity of supporting chunks
    relevance_score = sum(h["score"] for h in supporting) / n

    confidence = (W_SUPPORT * support_score
                + W_DIVERSITY * diversity_score
                + W_RELEVANCE * relevance_score)
    confidence = round(confidence, 3)

    if confidence >= 0.66:
        label = "HIGH"
    elif confidence >= 0.4:
        label = "MEDIUM"
    else:
        label = "LOW"

    return {
        "claim": claim,
        "confidence": confidence,
        "label": label,
        "reason": f"{n} chunks across {len(src_types)} source(s)",
        "n_support": n,
        "source_types": src_types,
        "evidence": [
            {"title": h["title"], "source_type": h["source_type"],
             "url": h["url"], "score": h["score"],
             "text": h["text"][:CHUNK_SIZE]}   # full chunk, so the LLM judge sees all of it
            for h in supporting[:3]       # top-3 citations
        ],
    }


def verify_claim(claim, k=TOP_K, hits=None):
    """STAGE 2: cosine score first, then LLM entailment check.
    Cosine knows TOPIC; the LLM confirms the evidence actually ENTAILS the claim.
    Downgrades to REJECTED if the LLM says the evidence doesn't support it."""
    base = score_claim(claim, k=k, hits=hits)
    if base["label"] == "REJECTED" or not base["evidence"]:
        return base  # stage-1 already killed it; no LLM call needed

    from src.llm import ask_raw  # lazy: cosine-only mode works without Ollama
    ev = "\n".join(f"- {e['title']}: {e['text']}" for e in base["evidence"])
    prompt = (
        "You are a fact-checker. Is the CLAIM SUPPORTED BY or CONSISTENT WITH the "
        "EVIDENCE below? Partial support counts as YES. Only answer NO if the evidence "
        "is unrelated or contradicts the claim.\n"
        f"CLAIM: {claim}\nEVIDENCE:\n{ev}\n\n"
        "First word YES or NO, then one short reason."
    )
    verdict = ask_raw(prompt, temperature=0).strip()   # 0 = same verdict every run
    supported = verdict.upper().startswith("YES")
    base["llm_verdict"] = verdict
    if not supported:
        base["label"] = "REJECTED"
        base["confidence"] = 0.0
        base["reason"] = "LLM entailment check: evidence does not support claim"
    return base


if __name__ == "__main__":
    tests = [
        "SAP is accelerating cloud and RISE migration revenue",          # well supported
        "SAP customers pushed back on the new API access policy",        # the DSAG tension
        "SAP is launching a consumer electric car next year",            # nonsense -> should REJECT
    ]
    for t in tests:
        r = score_claim(t)
        print(f"\nCLAIM: {t}")
        print(f"  -> {r['label']}  conf={r['confidence']}  ({r['reason']})")
        for e in r["evidence"]:
            print(f"     [{e['score']:.3f}] ({e['source_type']}) {e['title'][:55]}")
