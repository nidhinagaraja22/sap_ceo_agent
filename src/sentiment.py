"""
Sentiment analysis with FinBERT.

I used FinBERT rather than VADER. VADER is built for social-media language and tends to rate
formal SAP press releases as neutral, near 0. ProsusAI/finbert is BERT fine-tuned on financial
news, so it gives sensible positive, negative, and neutral labels on business text. It is
open-source, free, and runs locally.

Run with:  python -m src.sentiment
"""

import os
# MUST precede any transformers import — this machine's Anaconda TensorFlow segfaults.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "data" / "processed" / "docs_clean.json"
FINBERT = "ProsusAI/finbert"

_pipe = None


def get_pipe():
    """Lazy-load the FinBERT sentiment pipeline (downloads once, ~440MB)."""
    global _pipe
    if _pipe is None:
        from transformers import pipeline
        _pipe = pipeline("sentiment-analysis", model=FINBERT, truncation=True, max_length=512)
    return _pipe


def score_text(text):
    """One text -> {'label': positive|negative|neutral, 'score': 0..1}."""
    if not text or not text.strip():
        return {"label": "neutral", "score": 0.0}
    out = get_pipe()(text[:512])[0]
    return {"label": out["label"].lower(), "score": round(out["score"], 3)}


def _aggregate(scored):
    """Turn a list of scored docs into total / distribution / pct / net."""
    dist = {"positive": 0, "negative": 0, "neutral": 0}
    for d in scored:
        dist[d["label"]] += 1
    n = len(scored) or 1
    return {
        "total": len(scored),
        "distribution": dist,
        "pct": {k: round(100 * v / n, 1) for k, v in dist.items()},
        # net sentiment: -1 (all neg) .. +1 (all pos)
        "net": round((dist["positive"] - dist["negative"]) / n, 3),
    }


def score_documents(limit=None):
    """Score collected docs. Returns per-doc labels, an overall summary, AND a per-source
    breakdown. News/RSS/DDG only — Wikipedia is background, not market sentiment."""
    docs = json.loads(DOCS.read_text(encoding="utf-8"))
    market = [d for d in docs if d["source_type"] in ("duckduckgo", "rss")]
    if limit:
        market = market[:limit]

    pipe = get_pipe()
    texts = [(d["title"] + ". " + d["content"])[:512] for d in market]
    results = pipe(texts, batch_size=16)

    scored = []
    for d, r in zip(market, results):
        scored.append({
            "title": d["title"], "source_type": d["source_type"],
            "url": d["url"], "published": d["published"],
            "label": r["label"].lower(), "score": round(r["score"], 3),
        })

    # overall + one aggregate per source type
    by_source = {}
    for st in sorted({d["source_type"] for d in scored}):
        by_source[st] = _aggregate([d for d in scored if d["source_type"] == st])

    return {"summary": _aggregate(scored), "by_source": by_source, "documents": scored}


if __name__ == "__main__":
    res = score_documents()
    s = res["summary"]
    print("===== MARKET SENTIMENT (FinBERT) =====")
    print(f"  OVERALL ({s['total']} docs): net {s['net']:+.3f}  "
          f"pos {s['pct']['positive']}%  neg {s['pct']['negative']}%  neu {s['pct']['neutral']}%")
    print("\n  per source:")
    for st, a in res["by_source"].items():
        print(f"   {st:12s} ({a['total']:3d} docs): net {a['net']:+.3f}  "
              f"pos {a['pct']['positive']}%  neg {a['pct']['negative']}%  neu {a['pct']['neutral']}%")
    print("\n  sample headlines:")
    for d in res["documents"][:6]:
        print(f"   [{d['label']:8s} {d['score']}] ({d['source_type']}) {d['title'][:50]}")
