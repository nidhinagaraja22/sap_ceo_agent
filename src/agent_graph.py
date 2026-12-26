"""
Same strategic agent, but the orchestration is run by LangGraph instead of a hand-written
function. Each step of the workflow is a node in a StateGraph, the state flows between nodes,
and the tool choice is a real conditional edge:

    PLAN ─> DECIDE ─┬─(web)─> RETRIEVE_WEB ─┐
                    └─(kb)──> RETRIEVE_KB ──┴─> ANALYZE ─> RECOMMEND ─> VALIDATE ─> END

The node bodies reuse the exact same functions as src/agent.py (make_plan, analyze,
recommend, validate, route, retrieve, web_search), so the logic is identical — only the
orchestration layer changed from plain Python to a graph framework.

Run:  python -m src.agent_graph "Decide what SAP should prioritise in AI next quarter"
"""

import sys
from pathlib import Path
from typing import TypedDict, List, Dict, Any

sys.path.append(str(Path(__file__).resolve().parent.parent))
from langgraph.graph import StateGraph, START, END

from src.agent import make_plan, analyze, recommend, validate
from src.agentic_rag import route, web_search
from src.retrieve import retrieve
from src.llm import ask_raw
from config.sources import COMPANY
from config.settings import TOP_K, REL_THRESHOLD


def in_scope(goal):
    """Decide whether the goal is a strategic question about the company before the agent
    spends any work on it. Two checks: a cheap cosine pre-filter (is anything in the KB even
    related?), then an LLM yes/no (is this a strategic goal, not a generic definition?).
    Returns (ok, top_score)."""
    hits = retrieve(goal, k=3)
    top = hits[0]["score"] if hits else 0.0
    if top < REL_THRESHOLD:            # nothing in the KB is close -> clearly off-topic
        return False, top
    verdict = ask_raw(
        f"You advise the CEO of {COMPANY}. Is the input below a strategic business "
        f"question or goal about {COMPANY} — its strategy, market, products, AI plans, "
        f"risks, or competitors? A general definition (e.g. 'what is NLP') is NOT in scope. "
        f"Answer only YES or NO.\n\nINPUT: {goal}",
        temperature=0,
    ).strip().upper()
    return verdict.startswith("YES"), top


# ---- shared state that travels through the graph ----
class AgentState(TypedDict):
    goal: str
    plan: List[str]
    tool: str
    hits: List[Dict[str, Any]]
    analysis: Dict[str, List[str]]
    raw_recs: List[Dict[str, Any]]
    recommendations: List[Dict[str, Any]]
    trace: List[Dict[str, str]]


def _log(state, step, detail):
    state["trace"].append({"step": step, "detail": detail})
    return state


# ---- NODES (each reuses the same step functions as src/agent.py) ----
def plan_node(state: AgentState):
    state["plan"] = make_plan(state["goal"])
    return _log(state, "PLAN", f"{len(state['plan'])} steps")


def decide_node(state: AgentState):
    state["tool"] = route(state["goal"])
    return _log(state, "DECIDE", f"tool = {state['tool'].upper()}")


def retrieve_web_node(state: AgentState):
    state["hits"] = web_search(state["goal"]) or retrieve(state["goal"], k=TOP_K)
    return _log(state, "RETRIEVE", f"live web -> {len(state['hits'])} pieces of evidence")


def retrieve_kb_node(state: AgentState):
    state["hits"] = retrieve(state["goal"], k=TOP_K)
    return _log(state, "RETRIEVE", f"knowledge base -> {len(state['hits'])} pieces of evidence")


def analyze_node(state: AgentState):
    state["analysis"] = analyze(state["goal"], state["hits"])
    a = state["analysis"]
    return _log(state, "ANALYZE",
                f"{len(a['opportunities'])} opportunities, {len(a['risks'])} risks, "
                f"{len(a['trends'])} trends")


def recommend_node(state: AgentState):
    state["raw_recs"] = recommend(state["goal"], state["hits"], state["analysis"])
    return _log(state, "RECOMMEND", f"{len(state['raw_recs'])} draft recommendation(s)")


def validate_node(state: AgentState):
    state["recommendations"] = validate(state["raw_recs"], state["hits"])
    n_valid = sum(1 for r in state["recommendations"] if r["valid"])
    return _log(state, "VALIDATE",
                f"{n_valid}/{len(state['recommendations'])} passed the evidence check")


# ---- CONDITIONAL EDGE: pick the retrieval branch from the decided tool ----
def _route_branch(state: AgentState):
    return "web" if state["tool"] == "web" else "kb"


# ---- BUILD THE GRAPH ONCE ----
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("plan", plan_node)
    g.add_node("decide", decide_node)
    g.add_node("retrieve_web", retrieve_web_node)
    g.add_node("retrieve_kb", retrieve_kb_node)
    g.add_node("analyze", analyze_node)
    g.add_node("recommend", recommend_node)
    g.add_node("validate", validate_node)

    g.add_edge(START, "plan")
    g.add_edge("plan", "decide")
    g.add_conditional_edges("decide", _route_branch,
                            {"web": "retrieve_web", "kb": "retrieve_kb"})
    g.add_edge("retrieve_web", "analyze")
    g.add_edge("retrieve_kb", "analyze")
    g.add_edge("analyze", "recommend")
    g.add_edge("recommend", "validate")
    g.add_edge("validate", END)
    return g.compile()


_GRAPH = None


def run_agent(goal, k=TOP_K, verbose=True):
    """Drop-in replacement for src.agent.run_agent — same return shape, LangGraph inside."""
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()

    # scope gate: refuse off-topic goals before running the workflow
    ok, top = in_scope(goal)
    if not ok:
        if verbose:
            print(f"  [SCOPE] rejected — off-topic (top relevance {top:.2f})")
        return {
            "goal": goal,
            "out_of_scope": True,
            "message": (
                f"\"{goal}\" is outside this agent's scope. It advises on {COMPANY} "
                f"strategy using the SAP knowledge base — not general definitions or "
                f"unrelated topics. (top evidence relevance {top:.2f})"
            ),
            "plan": [], "tool": None,
            "analysis": {"opportunities": [], "risks": [], "trends": []},
            "recommendations": [],
            "trace": [{"step": "SCOPE", "detail": "rejected — off-topic goal"}],
            "evidence": [],
        }

    init: AgentState = {
        "goal": goal, "plan": [], "tool": "", "hits": [],
        "analysis": {"opportunities": [], "risks": [], "trends": []},
        "raw_recs": [], "recommendations": [], "trace": [],
    }
    final = _GRAPH.invoke(init)

    if verbose:
        for t in final["trace"]:
            print(f"  [{t['step']}] {t['detail']}")

    return {
        "goal": goal,
        "plan": final["plan"],
        "tool": final["tool"],
        "analysis": final["analysis"],
        "recommendations": final["recommendations"],
        "trace": final["trace"],
        "evidence": [
            {"n": i, "source_type": h["source_type"], "title": h["title"], "url": h["url"]}
            for i, h in enumerate(final["hits"], 1)
        ],
    }


if __name__ == "__main__":
    goal = sys.argv[1] if len(sys.argv) > 1 else \
        "Decide what SAP should prioritise in AI over the next quarter"
    print(f"\nGOAL: {goal}\n--- LANGGRAPH AGENT WORKFLOW ---")
    res = run_agent(goal)

    print("\n--- PLAN ---")
    for i, s in enumerate(res["plan"], 1):
        print(f"  {i}. {s}")

    print("\n--- VALIDATED RECOMMENDATIONS ---")
    for r in res["recommendations"]:
        mark = "VALID" if r["valid"] else "REJECTED"
        print(f"  [{mark}] ({r['priority']}) {r['recommendation']}")
