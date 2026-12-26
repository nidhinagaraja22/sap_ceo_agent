"""
The executive dashboard, built with Streamlit and styled in SAP colours.

It reads the precomputed data/processed/report.json, so there is no LLM call on page load and
it opens fast. The content is split across tabs, and the agent tabs run the agent live.

Run with:  streamlit run src/dashboard.py
"""

import json
import sys
from pathlib import Path

import streamlit as st
import plotly.graph_objects as go

sys.path.append(str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "data" / "processed" / "report.json"
LOGO = ROOT / "assets" / "sap_logo.svg"

# ── SAP brand palette ──
SAP_BLUE = "#0070F2"
SAP_DARK = "#0A2540"
SAP_GOLD = "#F0AB00"
SAP_GREEN = "#107E3E"
SAP_RED = "#BB0000"
SAP_GREY = "#5B738B"
SAP_SILVER = "#C8D2DC"   # light metallic silver — high-contrast text on dark

LEVEL_COLOR = {"high": SAP_RED, "medium": SAP_GOLD, "low": SAP_GREEN}
SRC_LABEL = {"duckduckgo": "DuckDuckGo news", "rss": "RSS feeds",
             "wikipedia": "Wikipedia", "news": "News"}

st.set_page_config(page_title="SAP AI CEO", page_icon="📊", layout="wide")


# ════════════════════ STYLE (premium dark) ════════════════════
# Dark backdrop + spacing. Chip badges keep their SAP_RED/GOLD/GREEN fills with white
# text, which stay readable against the dark surface.
CSS = """
<style>
  /* deep navy app + sidebar background */
  .stApp { background: linear-gradient(180deg, #0A1622 0%, #0A2540 100%); }
  section[data-testid="stSidebar"] { background: #0A1622; }
  .stApp, .stApp p, .stApp span, .stApp label, .stApp li { color: #C8D2DC; }
  h1, h2, h3, h4 { color: #FFFFFF !important; }

  .block-container { padding-top: 2.2rem; padding-bottom: 2rem; }
  h2, h3 { margin-top: 1.3rem !important; margin-bottom: 0.4rem !important; }

  /* metric cards: subtle glass panel */
  div[data-testid="stMetric"] {
      background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.10);
      border-radius: 10px; padding: 12px 16px;
  }

  .stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid rgba(255,255,255,0.12); }
  .stTabs [data-baseweb="tab"] { font-weight: 600; padding: 8px 16px; }

  .chip {
      display:inline-block; padding:3px 12px; border-radius:14px;
      color:#fff; font-size:12px; font-weight:700; vertical-align:middle;
  }
</style>
"""


def inject_style():
    st.markdown(CSS, unsafe_allow_html=True)


def chip(level):
    c = LEVEL_COLOR.get((level or "").lower(), SAP_GREY)
    return f'<span class="chip" style="background:{c}">{level or "—"}</span>'


def brand_layout(fig, height=280, margin=None, **kw):
    """Apply SAP-branded premium-dark styling to any figure."""
    fig.update_layout(
        template="plotly_dark",
        # transparent — blends into the dark app
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=margin or dict(l=10, r=10, t=30, b=10),
        font=dict(color=SAP_SILVER, family="Arial, Helvetica, sans-serif"),
        legend=dict(orientation="h"),
        **kw,
    )
    return fig


@st.cache_data
def load_report():
    if not REPORT.exists():
        return None
    return json.loads(REPORT.read_text(encoding="utf-8"))


# ════════════════════ DATAFRAME COLUMN CONFIGS ════════════════════
def conf_col(label="Confidence"):
    return st.column_config.ProgressColumn(label, min_value=0.0, max_value=1.0, format="%.2f")


def link_col(label="Source"):
    return st.column_config.LinkColumn(label, display_text="open ↗")


# ════════════════════ TAB RENDERERS ════════════════════
def render_overview(report, ov):
    st.subheader("At a Glance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Company",      ov["company"])
    c2.metric("Documents",    ov["n_documents"])
    c3.metric("Data sources", ov["n_sources"])
    c4.metric("Sentiment",    f"{report['sentiment']['summary']['net']:+.2f}")

    st.divider()
    left, right = st.columns([3, 2])
    with left:
        st.subheader("CEO Briefing")
        st.info(report.get("briefing", "—"))
    with right:
        st.subheader("Source Mix")
        sb = ov["sources_breakdown"]
        fig = go.Figure(go.Pie(
            labels=list(sb.keys()), values=list(sb.values()), hole=0.55,
            marker_colors=[SAP_BLUE, SAP_GOLD, SAP_GREY, SAP_GREEN],
        ))
        brand_layout(fig, height=260)
        st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Industry: {ov['industry']}")


def render_recommendations(report):
    st.subheader("Strategic Recommendations")
    st.caption(
        "Evidence-grounded actions for the CEO — each scored by the confidence guard.")
    st.divider()

    recs = report.get("recommendations", [])
    if not recs:
        st.info("No recommendations in current report.")
        return

    # reports built before the "valid" field existed fall back to the confidence score
    def is_valid(r):
        return r.get("valid", float(r.get("confidence", 0) or 0) > 0)

    rows = [{
        "Status": "✅ VALID" if is_valid(r) else "❌ REJECTED",
        "Priority": (r.get("priority") or "—").title(),
        "Recommendation": r["recommendation"],
        "Impact": r.get("expected_impact", ""),
        "Risk": r.get("risk", ""),
        "Confidence": float(r.get("confidence", 0) or 0),
        "Sources": ", ".join(r.get("sources", [])) or "—",
    } for r in recs]

    st.dataframe(
        rows, use_container_width=True, hide_index=True,
        column_config={
            "Status": st.column_config.TextColumn(width="small"),
            "Priority": st.column_config.TextColumn(width="small"),
            "Recommendation": st.column_config.TextColumn(width="large"),
            "Confidence": conf_col(),
        },
    )

    # flattened citations with clickable links
    cites = [
        {"Source": e["source_type"], "Title": e["title"], "Link": e["url"]}
        for r in recs if is_valid(r) for e in r.get("citations", [])
    ]
    if cites:
        with st.expander(f"Supporting evidence ({len(cites)} citations)"):
            st.dataframe(
                cites, use_container_width=True, hide_index=True,
                column_config={"Link": link_col()},
            )


def _intel_df(items):
    return [{
        "Title": i["title"],
        "Level": (i.get("level") or "—").title(),
        "Confidence": float(i.get("confidence", 0) or 0),
        "Sources": ", ".join(i.get("sources", [])) or "—",
    } for i in items]


def render_opps_risks(intel):
    col_o, col_r = st.columns(2)
    with col_o:
        st.subheader("💡 Opportunity Monitor")
        opps = intel.get("opportunities", [])
        if opps:
            st.dataframe(
                _intel_df(opps), use_container_width=True, hide_index=True,
                column_config={"Confidence": conf_col()},
            )
        else:
            st.caption("none")
    with col_r:
        st.subheader("⚠️ Risk Monitor")
        risks = intel.get("risks", [])
        if risks:
            st.dataframe(
                _intel_df(risks), use_container_width=True, hide_index=True,
                column_config={"Confidence": conf_col()},
            )
        else:
            st.caption("none")


def render_sentiment(report, intel):
    s = report["sentiment"]["summary"]
    g, b = st.columns(2)
    with g:
        st.subheader("Market Sentiment")
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=s["net"], number={"valueformat": "+.2f"},
            gauge={
                "axis": {"range": [-1, 1], "tickcolor": SAP_SILVER},
                "bar": {"color": SAP_BLUE},
                "bordercolor": "rgba(255,255,255,0.15)",
                "steps": [
                    {"range": [-1, -0.2], "color": "#3A1414"},   # dark crimson
                    # muted charcoal
                    {"range": [-0.2, 0.2], "color": "#2A2F36"},
                    # deep forest green
                    {"range": [0.2, 1], "color": "#10331F"},
                ],
            },
            title={"text": "net sentiment  (−1 bearish … +1 bullish)"},
        ))
        brand_layout(gauge, height=280, margin=dict(l=20, r=20, t=40, b=10))
        st.plotly_chart(gauge, use_container_width=True)
    with b:
        st.subheader("Sentiment Split")
        bar = go.Figure(go.Bar(
            x=["Positive", "Neutral", "Negative"],
            y=[s["pct"]["positive"], s["pct"]["neutral"], s["pct"]["negative"]],
            marker_color=[SAP_GREEN, SAP_GREY, SAP_RED],
        ))
        brand_layout(bar, height=280, yaxis_title="% of docs")
        st.plotly_chart(bar, use_container_width=True)
        st.caption(f"{s['total']} news/feed docs scored with FinBERT")

    by_source = report["sentiment"].get("by_source", {})
    if by_source:
        st.divider()
        st.subheader("Sentiment by Source")
        st.caption("Each source scored separately — official RSS feeds often read more "
                   "positive than open web news.")
        cols = st.columns(len(by_source))
        for col, (name, a) in zip(cols, by_source.items()):
            col.metric(SRC_LABEL.get(name, name), f"{a['net']:+.2f}",
                       help="net sentiment, −1 to +1")
            col.caption(f"{a['total']} docs")

        names = [SRC_LABEL.get(k, k) for k in by_source]
        grp = go.Figure()
        grp.add_bar(name="Positive", x=names,
                    y=[a["pct"]["positive"] for a in by_source.values()], marker_color=SAP_GREEN)
        grp.add_bar(name="Neutral", x=names,
                    y=[a["pct"]["neutral"] for a in by_source.values()], marker_color=SAP_GREY)
        grp.add_bar(name="Negative", x=names,
                    y=[a["pct"]["negative"] for a in by_source.values()], marker_color=SAP_RED)
        brand_layout(grp, height=300, barmode="group", yaxis_title="% of docs")
        st.plotly_chart(grp, use_container_width=True)

    st.divider()
    st.subheader("📡 Emerging Trends")
    trends = intel.get("trends", [])
    if trends:
        st.dataframe(
            _intel_df(trends), use_container_width=True, hide_index=True,
            column_config={"Confidence": conf_col()},
        )
    else:
        st.caption("none")


def render_tensions(report):
    st.subheader("⚡ Strategic Tensions")
    st.caption("Where sources disagree — conflicts a CEO must reconcile.")
    st.divider()
    tns = report.get("tensions", [])
    if not tns:
        st.info("No cross-source tensions detected in current data.")
        return
    rows = [{
        "Topic": tn["topic"],
        "Sources": ", ".join(tn["sources"]),
        "Report": tn["report"],
    } for tn in tns]
    st.dataframe(
        rows, use_container_width=True, hide_index=True,
        column_config={
            "Topic": st.column_config.TextColumn(width="medium"),
            "Report": st.column_config.TextColumn(width="large"),
        },
    )


def render_agent():
    st.subheader("🧠 Strategic AI Agent")
    st.caption("Explicit agent workflow: Goal → Plan → Retrieve → Analyze → Decide → "
               "Recommend → Validate")
    st.divider()

    goal = st.text_input(
        "Strategic goal:",
        placeholder="e.g. Decide what SAP should prioritise in AI over the next quarter",
        key="agent_goal",
    )
    run = st.button("Run agent", type="primary", key="agent_run")

    # run only on click or a new goal; cache result in session_state across tab switches
    if run and goal and goal != st.session_state.get("agent_done_goal"):
        try:
            with st.status("Agent thinking…", expanded=True) as status:
                status.update(label="Planning the approach…")
                from src.agent_graph import run_agent   # LangGraph-orchestrated
                res = run_agent(goal, verbose=False)
                # replay the trace the agent recorded, as live status lines
                for t in res["trace"]:
                    status.write(f"**{t['step']}** — {t['detail']}")
                status.update(
                    label="Done — recommendations validated", state="complete")
            st.session_state["agent_result"] = res
            st.session_state["agent_done_goal"] = goal
        except Exception as e:
            st.error(f"Agent unavailable: {e}\n\n"
                     "Check the LLM provider in config/settings.py. For Hugging Face, set "
                     "HF_TOKEN in your .env file.")

    res = st.session_state.get("agent_result")
    if res and res.get("out_of_scope"):
        st.error("🚫 " + res["message"])
        return
    if res:
        st.markdown("**Workflow trace:** " +
                    "  →  ".join(f"`{t['step']}`" for t in res["trace"]))
        st.markdown(f"**Tool chosen:** `{res['tool'].upper()}`")

        st.markdown("#### 1. Plan")
        for i, s in enumerate(res["plan"], 1):
            st.markdown(f"{i}. {s}")

        st.markdown("#### 2. Analysis")
        a, b, c = st.columns(3)
        a.markdown("**💡 Opportunities**\n\n" +
                   ("\n".join(f"- {x}" for x in res["analysis"]["opportunities"]) or "-"))
        b.markdown("**⚠️ Risks**\n\n" +
                   ("\n".join(f"- {x}" for x in res["analysis"]["risks"]) or "-"))
        c.markdown("**📡 Trends**\n\n" +
                   ("\n".join(f"- {x}" for x in res["analysis"]["trends"]) or "-"))

        st.markdown("#### 3. Validated recommendations")
        rows = [{
            "Status": "✅ VALID" if r["valid"] else "❌ REJECTED",
            "Priority": (r["priority"] or "—").title(),
            "Recommendation": r["recommendation"],
            "Impact": r["impact"],
            "Risk": r["risk"],
            "Confidence": float(r.get("confidence", 0) or 0),
            "Sources": ", ".join(r.get("sources", [])) or "—",
        } for r in res["recommendations"]]
        st.dataframe(
            rows, use_container_width=True, hide_index=True,
            column_config={
                "Status": st.column_config.TextColumn(width="small"),
                "Recommendation": st.column_config.TextColumn(width="large"),
                "Confidence": conf_col(),
            },
        )

        with st.expander("Evidence used"):
            ev = [{"Source": e["source_type"], "Title": e["title"], "Link": e["url"]}
                  for e in res["evidence"]]
            st.dataframe(ev, use_container_width=True, hide_index=True,
                         column_config={"Link": link_col()})


def render_quick_answer():
    st.subheader("💬 Quick Answer")
    st.caption("Self-correcting RAG: route → retrieve → grade → rewrite or web fallback → "
               "answer with citations")
    st.divider()

    question = st.text_input(
        "Question about SAP:",
        placeholder="e.g. What is SAP doing about AI in 2026?",
        key="qa_question",
    )
    run = st.button("Get answer", type="primary", key="qa_run")

    if run and question and question != st.session_state.get("qa_done_question"):
        try:
            with st.spinner("Checking the evidence…"):
                from src.agent_graph import in_scope
                from src.agentic_rag import agentic_answer
                ok, top = in_scope(question)
                res = agentic_answer(question, verbose=False) if ok else {
                    "out_of_scope": True, "top": top}
            st.session_state["qa_result"] = res
            st.session_state["qa_done_question"] = question
        except Exception as e:
            st.error(f"Quick answer unavailable: {e}\n\n"
                     "Check the LLM provider in config/settings.py.")

    res = st.session_state.get("qa_result")
    if not res:
        return
    if res.get("out_of_scope"):
        st.error("🚫 That question is outside this agent's scope. It only answers strategic "
                 f"questions about SAP. (top evidence relevance {res['top']:.2f})")
        return

    st.markdown(res["answer"])
    with st.expander("Decisions the agent made"):
        for t in res["trace"]:
            st.markdown(f"**{t['step']}** — {t['detail']}")
    with st.expander(f"Evidence used ({len(res['evidence'])})"):
        ev = [{"No.": e["n"], "Source": e["source_type"], "Title": e["title"],
               "Link": e["url"]} for e in res["evidence"]]
        st.dataframe(ev, use_container_width=True, hide_index=True,
                     column_config={"Link": link_col()})


# ════════════════════ APP ════════════════════
def main():
    inject_style()
    report = load_report()
    if report is None:
        st.error("No report.json found. Run:  python -m src.build_report")
        st.stop()

    ov, intel = report["overview"], report["intelligence"]

    # native logo + sidebar instead of a custom HTML banner
    if LOGO.exists():
        st.logo(str(LOGO), size="large")
    with st.sidebar:
        if LOGO.exists():
            st.image(str(LOGO), width=130)
        st.title("Strategic Intelligence Agent")
        st.caption("AI CEO advisor · open-source RAG · evidence-grounded")
        st.divider()
        st.metric("Last update", ov["last_update"])
        st.caption(f"{ov['company']} · {ov['industry']}")

    st.title("Strategic Intelligence Agent")
    st.caption(f"AI CEO advisor · evidence-grounded · {ov['last_update']}")

    t_over, t_recs, t_oppr, t_sent, t_tens, t_quick, t_agent = st.tabs([
        "🏠 Overview", "🎯 Recommendations", "💡 Opportunities & Risks",
        "📈 Sentiment & Trends", "⚡ Tensions", "💬 Quick Answer", "🧠 Strategic Agent",
    ])
    with t_over:
        render_overview(report, ov)
    with t_recs:
        render_recommendations(report)
    with t_oppr:
        render_opps_risks(intel)
    with t_sent:
        render_sentiment(report, intel)
    with t_tens:
        render_tensions(report)
    with t_quick:
        render_quick_answer()
    with t_agent:
        render_agent()

    st.divider()
    st.caption(
        f"Generated {report.get('generated_at', '')[:16]}"
        "  ·  ChromaDB · BAAI/bge-base-en-v1.5 · FinBERT · Streamlit"
    )


if __name__ == "__main__":
    main()
