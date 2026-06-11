from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage

load_dotenv()

from .astrology_engine import build_chart, summarize_chart
from .evaluate import log_chat, run_langsmith_eval
from .ingest import ingest
from .graph import build_graph
from .llm import generate_reading
from .schemas import (
    AnalyzeResponse,
    BirthInput,
    ChartResponse,
    ChatRequest,
    ChatResponse,
    EvalResponse,
    ReadingResponse,
)

# ---------------------------------------------------------------------------
# Startup: run ingest (fast if store already exists), build graph
# ---------------------------------------------------------------------------

_compiled_graph = None
_vectorstore: Optional[Chroma] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _compiled_graph, _vectorstore
    _vectorstore = await asyncio.to_thread(ingest)
    _compiled_graph = build_graph()
    print("[startup] Ingest complete. Graph ready.")
    yield


app = FastAPI(title="Vedic Astrology AI Agent — Final RAG", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://192.168.68.56:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _retrieve_passages(query: str, k: int = 3) -> list[str]:
    if _vectorstore is None:
        return []
    docs = _vectorstore.similarity_search(query, k=k)
    return [doc.page_content for doc in docs]


# ---------------------------------------------------------------------------
# Existing endpoints (same API contract as Phase 1)
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"status": "ok", "graph_ready": _compiled_graph is not None}


@app.post("/api/chart", response_model=ChartResponse)
def chart(payload: BirthInput):
    return build_chart(payload)


@app.post("/api/reading", response_model=ReadingResponse)
def reading(payload: BirthInput):
    chart_obj = build_chart(payload)
    passages = _retrieve_passages(summarize_chart(chart_obj))
    return generate_reading(chart_obj, passages)


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(payload: BirthInput):
    chart_obj = build_chart(payload)
    passages = _retrieve_passages(summarize_chart(chart_obj))
    reading_obj = generate_reading(chart_obj, passages)
    return AnalyzeResponse(chart=chart_obj, reading=reading_obj)


# ---------------------------------------------------------------------------
# New RAG chat endpoint (LangGraph)
# ---------------------------------------------------------------------------

@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    if _compiled_graph is None:
        raise HTTPException(status_code=503, detail="Graph not initialised — server is starting up.")

    config = {"configurable": {"thread_id": payload.session_id}}

    state = _compiled_graph.invoke(
        {
            "query": payload.message,
            "chart_context": payload.chart_summary or "",
            "messages": [HumanMessage(content=payload.message)],
            "turn": 0,
        },
        config=config,
    )

    answer = state["answer"]
    sources = state.get("sources", [])

    # Persist interaction to CSV for later LangSmith evaluation
    log_chat(
        session_id=payload.session_id,
        question=payload.message,
        answer=answer,
        sources=sources,
    )

    return ChatResponse(
        answer=answer,
        sources=sources,
        session_id=payload.session_id,
    )


@app.post("/api/evaluate", response_model=EvalResponse)
def evaluate():
    result = run_langsmith_eval()
    return EvalResponse(**result)
