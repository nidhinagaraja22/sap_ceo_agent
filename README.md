# SAP AI CEO - Strategic Intelligence Agent

This project is an AI agent built around SAP. It collects live information about the company,
reasons over it with an open-source LLM, and produces strategic recommendations of the kind a
CEO would actually use: "if I had to decide today, what would I do and why?"

It is an agent, not just an LLM call. Given a goal it follows an explicit workflow and shows
every step:

    Goal -> Plan -> Retrieve -> Analyze -> Decide -> Recommend -> Validate

It plans before acting, decides which tool to use on its own, uses tools beyond the LLM
(semantic search, live web search, sentiment), analyses opportunities, risks, and trends, and
validates every recommendation against the evidence before showing it.

The workflow is orchestrated with **LangGraph**: each step is a node in a state graph and the
tool choice is a real conditional edge, so the framework manages the sequencing and branching
while the logic stays testable.

The LLM is an open-source model that runs locally through Ollama (Phi-4-mini by default). The
Hugging Face Inference API is a one-line alternative (Qwen by default; Llama, Mistral, or Phi
also work). The rest of the stack uses only free tools: ChromaDB for the vector store, BAAI embeddings,
FinBERT for sentiment, and Streamlit for the dashboard. No paid LLM API (OpenAI, Anthropic,
Gemini) is used.

## 1. Quick start

```bash
# create the virtual environment and install dependencies
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# start the local LLM (macOS; on other systems install Ollama from ollama.com)
brew install ollama && brew services start ollama
ollama pull phi4-mini

# build the knowledge base (run these in order)
python -m src.collect        # collect live data    -> data/raw/latest.json
python -m src.preprocess     # clean and chunk       -> data/processed/chunks.json
python -m src.embed          # embed into ChromaDB   -> data/chroma/

# run the heavy analysis once and save it
python -m src.build_report   # -> data/processed/report.json

# measure how accurate the validation guard is
python -m src.evaluate       # -> eval/results.json

# run the agent from the command line (LangGraph-orchestrated)
python -m src.agent_graph "Decide what SAP should prioritise in AI next quarter"

# run the API tests (no model needed)
python -m pytest

# start the API, then open http://localhost:8000/docs to try it
uvicorn src.api:app --reload

# launch the dashboard
streamlit run src/dashboard.py      # opens http://localhost:8501
```

To use the Hugging Face Inference API instead, set `LLM_PROVIDER = "huggingface"` in
`config/settings.py` and put a free token (huggingface.co/settings/tokens) in a `.env` file at
the project root: `HF_TOKEN=hf_...`. The `.env` is gitignored and loaded automatically; never
commit the token.


## 2. Architecture

The system has four stages: data comes in, gets processed into a searchable store, the agent
reasons over it, and the results are shown on a dashboard.

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  1. SOURCES                                                                    │
│     DuckDuckGo news   ·   RSS feeds (SAP / TechCrunch / Yahoo)   ·   Wikipedia │
│                                   │  collect.py                                 │
└───────────────────────────────────┼────────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  2. PROCESSING                                                                 │
│     clean · dedup · chunk 500/50         (preprocess.py)                        │
│     embed with BAAI/bge -> ChromaDB      (embed.py)                             │
│     semantic search at query time        (retrieve.py)                          │
└───────────────────────────────────┼────────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  3. REASONING                                                                  │
│                                                                                │
│   AGENT  (LangGraph StateGraph — src/agent_graph.py)                           │
│                                                                                │
│     START → plan → decide ─┬─(web)→ retrieve_web ─┐                            │
│                            └─(kb)─→ retrieve_kb ──┴→ analyze → recommend →     │
│                                                          validate → END        │
│                                                                                │
│   tools used by the nodes:                                                     │
│     retrieve()      semantic search over ChromaDB         (retrieve.py)         │
│     web_search()    live DuckDuckGo                       (agentic_rag.py)      │
│     verify_claim()  confidence guard, cosine + LLM        (confidence.py)       │
│                                                                                │
│   batch analysis baked into report.json (build_report.py):                     │
│     opportunities / risks / trends   (intelligence.py)                         │
│     strategic tensions               (contradiction.py)                        │
│     recommendations + briefing       (recommendations.py)                      │
│     per-source sentiment, FinBERT    (sentiment.py)                            │
│                                                                                │
│   LLM access for every step goes through one door: ask_raw()  (llm.py)         │
│     -> Ollama, local (default)  /  Hugging Face Inference API (optional)        │
└───────────────────────────────────┼────────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  4. DASHBOARD  (Streamlit, dark SAP theme — dashboard.py)                       │
│     Overview · Recommendations · Opportunities & Risks · Sentiment & Trends ·  │
│     Tensions · Quick Answer (live RAG) · Strategic Agent (live LangGraph run)  │
└──────────────────────────────────────────────────────────────────────────────┘
```

## 3. Data flow

Raw JSON gets cleaned and deduplicated into unique documents, those are chunked into roughly
1,100 pieces, and the pieces are embedded into ChromaDB. At query time the user's question is
embedded the same way and the closest chunks come back.

There are two ways the system runs:

- The heavy analysis (opportunities, risks, sentiment, tensions, recommendations) is run
  once by `build_report.py` and saved to `report.json`. The dashboard just loads that file,
  so it opens instantly and the demo does not stall waiting on the model.
- The "Quick Answer" and "Strategic Agent" tabs run live and show the workflow steps and
  routing decisions made along the way.

## 4. The agent workflow

The agent is what turns this from "an LLM with RAG" into an actual agent. It runs a fixed,
visible workflow and records every step in a trace.

1. **Plan.** Before doing anything, the LLM turns the goal into a short ordered plan.
2. **Decide.** The LLM chooses a tool on its own: the knowledge base, or live web search if
   the goal needs fresh information.
3. **Retrieve.** It gathers evidence with that tool (semantic search over ChromaDB, or live
   DuckDuckGo).
4. **Analyze.** It pulls opportunities, risks, and trends out of the retrieved evidence.
5. **Recommend.** It turns the analysis into concrete recommendations with priority, impact,
   and risk.
6. **Validate.** Each recommendation is checked against the evidence with the two-stage guard
   (a cosine relevance gate, then an LLM entailment check). If the agent used live web search,
   the check runs against those web results; otherwise it searches the knowledge base. Anything
   the evidence does not support is marked rejected and not presented as a confident
   recommendation.

### Orchestration

The orchestration uses **LangGraph** (`src/agent_graph.py`). The workflow is a `StateGraph`:

- each step above is a **node**,
- a typed `AgentState` carries the goal, plan, evidence, analysis, and recommendations between
  nodes,
- the Plan/Decide tool choice is a **conditional edge** that routes to either `retrieve_web`
  or `retrieve_kb`,
- the node bodies reuse the same step functions, so the framework manages sequencing and
  branching while the domain logic stays in plain, testable functions.

`src/agent.py` keeps the same workflow written as hand-rolled Python and is retained as a
fallback; both expose an identical `run_agent(goal)`, so switching is a one-line import change.

Underneath, the basic RAG step is still the core: embed the query with bge, retrieve the
top-k chunks from ChromaDB by cosine similarity, put them into the prompt as evidence, and
generate an answer that cites `[n]`. A lighter corrective loop (route, retrieve, grade,
rewrite or web-fallback, generate) lives in `agentic_rag.py`; the agent reuses its `route`
and `web_search` tools.

### API

`src/api.py` exposes the quick-answer agent over HTTP with FastAPI, so other software can use it
without the dashboard.

| Endpoint | Purpose |
|----------|---------|
| `GET /health` | Is the service up, and which model does it use? |
| `POST /ask` | Send `{"question": "..."}`, get the answer, its evidence, the tool chosen, and the steps |

Pydantic models define the request and response. An empty or overlong question is refused with
status 422 before any model is called, an off-topic question comes back with `in_scope: false`,
and an unreachable model gives 503.

## 5. Technology choices

| Layer | What I used | Reason |
|-------|-------------|--------|
| Data | `ddgs`, `feedparser`, Wikipedia REST API | three free, independent sources |
| Chunking | `RecursiveCharacterTextSplitter` at 500/50 | small chunks retrieve precisely, overlap keeps context |
| Embeddings | `BAAI/bge-base-en-v1.5` | open-source and good on English business text |
| Vector store | ChromaDB (cosine, HNSW, persistent) | local, free, fast nearest-neighbour search |
| LLM | Phi-4-mini through Ollama (Hugging Face Inference API with Qwen2.5-7B-Instruct optional) | open-source models, no paid API; provider switches in one line |
| Orchestration | LangGraph `StateGraph` | nodes + conditional edges manage the agent workflow |
| Sentiment | FinBERT (`ProsusAI/finbert`) | trained on financial text, unlike VADER |
| Dashboard | Streamlit and Plotly (dark SAP theme) | quick to build and easy to read |
| API | FastAPI and Pydantic, tested with pytest | validates requests and documents itself at `/docs` |
| Plumbing | LangChain (text splitter), `huggingface_hub` | standard RAG and inference wiring |

## 6. Design decisions

- The guards work in two stages. Cosine similarity tells you a chunk is on the same topic,
  but not whether it actually supports the claim. So both the confidence guard and the
  tension detector pre-filter with embeddings first, then ask the LLM to confirm. This is
  the main idea of the project.
- Precomputing into `report.json` keeps the dashboard fast and means the demo will not hang
  on the model mid-presentation.
- Every model name, threshold, and k value lives in `config/settings.py`.
- I picked FinBERT over VADER because VADER is built for social-media text and rates formal
  SAP press releases as neutral. FinBERT is fine-tuned on financial news.
- The agent is a controlled workflow rather than a full ReAct agent. A small open-source model
  is not reliable at producing tool-call syntax, but it handles short planning and yes/no
  decisions well, so an explicit Goal-to-Validate workflow is both more reliable and easier to
  explain. LangGraph models that workflow directly as a graph.
- The LLM runs locally through Ollama by default, so the project works without an API key. The
  Hugging Face Inference API can be switched on in one line to use a larger open-source model
  (Qwen, Llama, Mistral, Phi).

## 7. The standout features

The confidence guard in `confidence.py` scores every claim from how many chunks support it,
how many different sources back it, and how relevant they are. If nothing clears the strong-
evidence threshold the claim is rejected outright. For every recommendation, a second LLM pass
then checks the evidence actually entails the claim. The rule is: no evidence, no
recommendation. Opportunities, risks, and trends are short titles rather than full claims, so
they get the first-stage score only.

The contradiction detector in `contradiction.py` looks for places where sources disagree,
for example a strong cloud quarter in the press versus survey doubts about S/4HANA adoption.
It only counts a tension when more than one source type is involved, so it is really
comparing official messaging against customer or analyst reality.

Sentiment is scored **per source**, not just in aggregate (`sentiment.py`). FinBERT labels
each document, then the scores are aggregated separately for DuckDuckGo news and the RSS
feeds, so you can see when open-web coverage and official feeds disagree. Wikipedia is
excluded as background, not market signal.

The agentic loop in `agentic_rag.py` ties the quick-answer tab together: the model routes the
query, grades its own evidence, and corrects itself by rewriting or falling back to the web.

## 8. Project structure

```
config/
  __init__.py        loads .env (HF_TOKEN), sets USE_TF=0
  settings.py        all tunables (models, chunk size, k, thresholds)
  sources.py         queries, RSS feeds, wiki pages, company name
src/
  collect.py         collect from DuckDuckGo, RSS, Wikipedia
  preprocess.py      clean, dedup, chunk
  embed.py           embed chunks into ChromaDB
  retrieve.py        shared semantic retriever
  llm.py             LLM wrapper (Ollama by default, or Hugging Face API)
  agent_graph.py     the agent orchestrated with LangGraph (StateGraph)
  agent.py           the same workflow as hand-written Python (fallback)
  agentic_rag.py     corrective RAG loop + route/web_search tools used by the agent
  confidence.py      evidence-grounded confidence guard (validation)
  evaluate.py        measures the guard on the labelled claims in eval/
  contradiction.py   strategic-tension detector
  intelligence.py    opportunities, risks, trends
  sentiment.py       FinBERT market sentiment, per source
  recommendations.py strategic recommendations and CEO briefing
  api.py             FastAPI service: GET /health, POST /ask
  build_report.py    runs all the analysis once and saves report.json
  dashboard.py       the Streamlit dashboard (dark SAP theme)
tests/
  test_api.py        API tests with a stand-in agent
eval/
  claims.json        30 labelled claims (15 supported, 15 unsupported)
  results.json       output of src/evaluate.py
assets/
  sap_logo.svg       logo used by st.logo and the sidebar
data/
  raw/               collected json
  processed/         chunks.json, docs_clean.json, report.json
  chroma/            persistent vector store
```

## 9. Size and evaluation

- 100+ documents from 3 sources, about 1,100 chunks. The sources are live, so exact counts
  change with every collection; `python -m src.preprocess` prints them.
- Embeddings: BAAI/bge-base-en-v1.5, 768 dimensions, ChromaDB with cosine distance
- LLM: Phi-4-mini through Ollama by default, temperature 0.2 (0 for validation)
- Orchestration: LangGraph StateGraph, 7 nodes, 1 conditional edge

**How the validation guard is evaluated.** `python -m src.evaluate` runs 30 labelled claims
through the guard: 15 that the Wikipedia pages in the knowledge base support, and 15 that they
do not. Most of the unsupported ones are near misses (right company, wrong year). It reports
accuracy for the similarity threshold alone and for both stages, so the effect of the LLM check
is visible, and saves every verdict to `eval/results.json`.

**Result** with Phi-4-mini on 26 December 2026 (147 documents, 1,143 chunks):

| | Correct | True claims accepted | False claims rejected |
|---|---|---|---|
| Similarity threshold only | 18/30 (60%) | 15/15 | 3/15 |
| Both stages | 26/30 (87%) | 15/15 | 11/15 |

All four mistakes are false claims that the model accepted. In three of them its explanation
contradicts its own YES. The prompt asks for the verdict first, so a next step is to ask for the
reasoning before the verdict and measure that on new claims.

**Limits.** 30 claims is a small set, and they are factual statements, while the agent's
recommendations are advice. The score shows how well the guard spots unsupported facts, not how
good the recommendations are. The thresholds should not be tuned on these same claims.

## 10. Where each deliverable lives

| Deliverable | File |
|-------------|------|
| Live data collection (100+ docs, 3+ sources) | `collect.py` |
| Knowledge repository | ChromaDB and JSON |
| Information processing | `preprocess.py`, `embed.py` |
| Strategic intelligence engine | `intelligence.py` |
| AI agent (Plan, Decide, Analyze, Recommend, Validate) | `agent_graph.py` (LangGraph), `agent.py` |
| Workflow orchestration | `agent_graph.py` (LangGraph StateGraph) |
| Corrective RAG loop + agent tools (route, web search) | `agentic_rag.py` |
| Evidence-based recommendations + validation | `recommendations.py`, `confidence.py` |
| Validation accuracy test | `evaluate.py`, `eval/claims.json` |
| Per-source sentiment | `sentiment.py` |
| Executive dashboard | `dashboard.py` |
