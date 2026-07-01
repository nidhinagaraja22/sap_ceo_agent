"""
Agentic RAG. Instead of a fixed "retrieve then generate" path, the LLM makes decisions
inside the loop. This follows the Corrective/Adaptive RAG idea (CRAG):

  1. Route: the LLM decides whether the knowledge base or live web fits the question.
  2. Retrieve the evidence.
  3. Grade: the LLM judges whether that evidence is enough to answer, yes or no.
  4. Rewrite: if it is weak, the LLM rewrites the query and retrieves again.
  5. Fallback: if it is still weak, search DuckDuckGo live.
  6. Generate the grounded answer with citations.

I used a controlled loop rather than a full ReAct agent on purpose. phi4-mini is small and
not reliable at producing tool-call syntax, but each step here is a short yes/no or a query
rewrite, which it handles well, so the live demo stays stable. Every decision is saved to
`trace` so the dashboard and the oral can show the reasoning.

Run with:  python -m src.agentic_rag "What is SAP doing about AI in 2026?"
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.retrieve import retrieve
from src.llm import ask_raw
from config.sources import COMPANY, DDG_MAX_PER_QUERY
from config.settings import TOP_K, GRADE_FLOOR


# ---- TOOL 1: knowledge base (ChromaDB) -- already have it via retrieve() ----

# ---- TOOL 2: live web (DuckDuckGo) ----
def web_search(query, n=DDG_MAX_PER_QUERY):
    from ddgs import DDGS
    hits = []
    # news endpoint is flaky / rate-limited; fall back to text search if it's empty
    for method in ("news", "text"):
        try:
            with DDGS() as ddgs:
                fn = getattr(ddgs, method)
                for h in fn(query, max_results=n):
                    hits.append({
                        "text": h.get("body") or h.get("excerpt") or h.get("title", ""),
                        "title": h.get("title", ""),
                        "url": h.get("url") or h.get("href", ""),
                        "source_type": "live_web",
                        "score": None,
                    })
            if hits:
                break
        except Exception as e:
            print(f"  [web_search {method} failed: {e}]")
    return hits


# ---- DECISION 1: route ----
def route(question):
    """LLM decides: does this need LIVE web (recent/breaking) or the KB suffices?"""
    prompt = (
        f"A user asks about {COMPANY}: '{question}'\n"
        "Does answering this need TODAY'S live web news, or is a stored knowledge base "
        "enough? Reply one word: WEB or KB."
    )
    out = ask_raw(prompt).strip().upper()
    return "web" if "WEB" in out[:6] else "kb"


# ---- DECISION 2: grade evidence ----
def grade(question, hits):
    """LLM judges whether retrieved evidence is enough to answer. Returns bool."""
    if not hits:
        return False
    if all(h["score"] is not None and h["score"] < GRADE_FLOOR for h in hits):
        return False  # cheap pre-check before spending an LLM call
    snippet = "\n".join(f"- {h['text'][:160]}" for h in hits[:5])
    prompt = (
        f"QUESTION: {question}\nEVIDENCE:\n{snippet}\n\n"
        "Is this evidence sufficient and relevant to answer the question? "
        "Reply one word: YES or NO."
    )
    out = ask_raw(prompt).strip().upper()
    return out.startswith("YES")


# ---- DECISION 3: rewrite query ----
def rewrite(question):
    """LLM rewrites a weak query into a sharper search query."""
    prompt = (
        f"Rewrite this into a better search query for finding {COMPANY} information. "
        f"Reply with ONLY the query, no quotes.\nOriginal: {question}"
    )
    return ask_raw(prompt).strip().strip('"')[:120]


# ---- GENERATE ----
def generate(question, hits):
    evidence = "\n".join(
        f"[{i}] ({h['source_type']}) {h['title']}: {h['text'][:240]}"
        for i, h in enumerate(hits, 1)
    )
    prompt = (
        f"You are the Chief Strategy Advisor to the CEO of {COMPANY}. Use ONLY the "
        f"evidence. Cite [n]. Be decisive, end with a one-line ACTION.\n\n"
        f"EVIDENCE:\n{evidence}\n\nQUESTION: {question}"
    )
    return ask_raw(prompt).strip()


# ---- THE AGENTIC LOOP ----
def agentic_answer(question, k=TOP_K, verbose=True):
    trace = []

    def log(step, detail):
        trace.append({"step": step, "detail": detail})
        if verbose:
            print(f"  [{step}] {detail}")

    # 1. ROUTE
    chosen = route(question)
    log("ROUTE", f"chose {chosen.upper()}")

    # 2. RETRIEVE (first attempt)
    if chosen == "web":
        hits = web_search(question)
        log("RETRIEVE", f"live web -> {len(hits)} hits")
        if not hits:                       # web flaky/empty -> immediate KB fallback
            hits = retrieve(question, k=k)
            log("FALLBACK", f"web empty -> knowledge base -> {len(hits)} hits")
    else:
        hits = retrieve(question, k=k)
        log("RETRIEVE", f"knowledge base -> {len(hits)} hits")

    # 3. GRADE
    if not grade(question, hits):
        log("GRADE", "evidence WEAK -> correcting")

        # 4. REWRITE + retry on KB
        q2 = rewrite(question)
        log("REWRITE", f"new query: {q2}")
        hits2 = retrieve(q2, k=k)

        if grade(q2, hits2):
            hits = hits2
            log("RECOVER", "rewrite fixed it")
        else:
            # 5. FALLBACK to live web
            log("FALLBACK", "still weak -> live web search")
            web = web_search(question)
            hits = web if web else (hits2 or hits)
    else:
        log("GRADE", "evidence sufficient")

    # 6. GENERATE
    answer = generate(question, hits)
    log("GENERATE", "answer produced")

    return {
        "question": question,
        "answer": answer,
        "route": chosen,
        "trace": trace,
        "evidence": [
            {"n": i, "source_type": h["source_type"], "title": h["title"], "url": h["url"]}
            for i, h in enumerate(hits, 1)
        ],
    }


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "What is SAP doing about AI in 2026?"
    print(f"\nQ: {q}\n--- AGENT DECISIONS ---")
    res = agentic_answer(q)
    print("\n--- ANSWER ---")
    print(res["answer"])
