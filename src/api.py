"""
HTTP API for the agent, built with FastAPI.

It lets other software use the quick-answer agent without opening the dashboard:

  GET  /health   is the service up, and which model does it use?
  POST /ask      send a question, get an answer with its evidence and the steps taken

Pydantic models define what goes in and what comes out. A request that does not match is
refused with status 422 before any model is called.

Run with:  uvicorn src.api:app --reload      then open http://localhost:8000/docs
"""

from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from config.settings import HF_MODEL, LLM_PROVIDER, OLLAMA_MODEL
from src.agent_graph import in_scope
from src.agentic_rag import agentic_answer
from src.llm import LLMError

app = FastAPI(title="SAP Strategic Intelligence API", version="1.0.0")


# ---- what goes in ----
class AskRequest(BaseModel):
    # spaces are stripped first, so a question of only spaces counts as empty
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=5, max_length=500,
                          examples=["What is SAP doing about AI in 2026?"])


# ---- what comes out ----
class Step(BaseModel):
    step: str
    detail: str


class Evidence(BaseModel):
    n: int                 # matches the [n] citations in the answer
    source_type: str
    title: str
    url: str


class AskResponse(BaseModel):
    question: str
    in_scope: bool
    answer: Optional[str] = None      # None when the question is out of scope
    tool: Optional[str] = None        # "kb" (knowledge base) or "web"
    steps: List[Step] = []
    evidence: List[Evidence] = []


class HealthResponse(BaseModel):
    status: str
    provider: str
    model: str


# ---- endpoints ----
@app.get("/health", response_model=HealthResponse)
def health():
    model = OLLAMA_MODEL if LLM_PROVIDER == "ollama" else HF_MODEL
    return HealthResponse(status="ok", provider=LLM_PROVIDER, model=model)


# A plain "def", not "async def": the model call blocks, so FastAPI runs it in a worker
# thread and the service can still answer other requests, such as /health.
@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    try:
        ok, _ = in_scope(request.question)
        if not ok:
            return AskResponse(question=request.question, in_scope=False)
        result = agentic_answer(request.question, verbose=False)
    except LLMError as e:
        # 503 = "try again later": the request was fine, but the model is not reachable
        raise HTTPException(status_code=503, detail="The language model is not available.") from e

    return AskResponse(
        question=request.question,
        in_scope=True,
        answer=result["answer"],
        tool=result["route"],
        steps=result["trace"],
        evidence=result["evidence"],
    )
