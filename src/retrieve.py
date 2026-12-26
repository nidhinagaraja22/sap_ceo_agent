"""
Shared semantic retriever over ChromaDB.

This is used by the confidence scorer, the contradiction detector, and the agent. bge models
work best when the query has an instruction prefix added, which is done here.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.embed import get_embedder, get_collection
from config.settings import EMBED_QUERY_PREFIX as BGE_QUERY_PREFIX, TOP_K

_model = None
_col = None


def _lazy():
    global _model, _col
    if _model is None:
        _model = get_embedder()
        _col = get_collection()
    return _model, _col


def retrieve(query, k=TOP_K, source_type=None):
    """Return list of hits: {text, score, source_type, title, url, published}."""
    model, col = _lazy()
    q_emb = model.encode([BGE_QUERY_PREFIX + query],
                        normalize_embeddings=True).tolist()
    where = {"source_type": source_type} if source_type else None
    res = col.query(query_embeddings=q_emb, n_results=k, where=where)

    hits = []
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]
    for text, meta, dist in zip(docs, metas, dists):
        hits.append({
            "text": text,
            "score": round(1 - dist, 4),     # cosine distance -> similarity
            "source_type": meta["source_type"],
            "title": meta["title"],
            "url": meta["url"],
            "published": meta.get("published", ""),
        })
    return hits


def score_hits(query, hits):
    """Score evidence we already hold against a query, best match first.

    Live web results come back without a similarity score, so they are embedded here with the
    same model as the knowledge base. That puts both on the same 0-to-1 scale."""
    hits = [h for h in hits if (h.get("text") or "").strip()]
    if not hits:
        return []
    model, _ = _lazy()
    vecs = model.encode([BGE_QUERY_PREFIX + query] + [h["text"] for h in hits],
                        normalize_embeddings=True)
    sims = [float(v @ vecs[0]) for v in vecs[1:]]     # normalised, so dot product = cosine
    scored = [{**h, "score": round(s, 4)} for h, s in zip(hits, sims)]
    return sorted(scored, key=lambda h: h["score"], reverse=True)


if __name__ == "__main__":
    # smoke test
    for h in retrieve("SAP cloud growth and RISE strategy", k=5):
        print(f"[{h['score']:.3f}] ({h['source_type']:10s}) {h['title'][:60]}")
