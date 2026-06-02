"""
Aradhana FastAPI server.
Endpoints:
  POST /chat/stream   — streaming SSE chat response
  POST /chat          — non-streaming single response
  GET  /health        — health check
"""

from __future__ import annotations
import json
import logging
import os
import uuid
from typing import Optional, AsyncGenerator

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from pydantic import BaseModel, field_validator
import re

from agent.graph import build_graph
from agent.state import AgentState, BirthDetails

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Aradhana AstroAgent", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store (replace with Redis/DB for production)
_sessions: dict[str, AgentState] = {}


# ── Request / Response models ─────────────────────────────────────────────────

class BirthDetailsIn(BaseModel):
    date: str           # YYYY-MM-DD
    time: str = "unknown"
    place: str

    @field_validator("date")
    @classmethod
    def validate_date(cls, v):
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", v):
            raise ValueError("date must be YYYY-MM-DD")
        return v


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str
    birth_details: Optional[BirthDetailsIn] = None


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    tool_calls_made: list[str]


# ── Helpers ────────────────────────────────────────────────────────────────────

def _get_or_create_session(session_id: Optional[str], birth_details: Optional[BirthDetailsIn]) -> tuple[str, AgentState]:
    sid = session_id or str(uuid.uuid4())
    if sid not in _sessions:
        bd: Optional[BirthDetails] = None
        if birth_details:
            bd = BirthDetails(
                date=birth_details.date,
                time=birth_details.time,
                place=birth_details.place,
                lat=None, lng=None, timezone=None,
            )
        _sessions[sid] = AgentState(
            messages=[],
            birth_details=bd,
            birth_chart=None,
            session_id=sid,
            intent="",
            tool_outputs={},
            streaming_text="",
        )
    elif birth_details:
        # Update birth details if provided in a subsequent call
        _sessions[sid]["birth_details"] = BirthDetails(
            date=birth_details.date,
            time=birth_details.time,
            place=birth_details.place,
            lat=None, lng=None, timezone=None,
        )
    return sid, _sessions[sid]


def _extract_tool_calls(messages) -> list[str]:
    calls = []
    for m in messages:
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                calls.append(tc.get("name", "unknown"))
    return calls


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "service": "aradhana-astroagent"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Non-streaming chat endpoint."""
    sid, state = _get_or_create_session(req.session_id, req.birth_details)

    # Inject birth details hint into user message if we have them
    user_content = req.message
    if state.get("birth_details") and not state.get("birth_chart"):
        bd = state["birth_details"]
        user_content = (
            f"{req.message}\n\n"
            f"[My birth details: date={bd['date']}, time={bd['time']}, place={bd['place']}]"
        )

    state["messages"].append(HumanMessage(content=user_content))

    graph = build_graph()
    result = graph.invoke(state)

    _sessions[sid] = result

    # Extract final AI text
    reply = ""
    for m in reversed(result["messages"]):
        if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
            reply = m.content
            break

    tool_calls = _extract_tool_calls(result["messages"])

    return ChatResponse(session_id=sid, reply=reply, tool_calls_made=tool_calls)


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """
    Streaming SSE endpoint.
    Emits events:
      data: {"type": "token",     "content": "..."}
      data: {"type": "tool_call", "name": "tool_name", "status": "calling|done"}
      data: {"type": "done",      "session_id": "..."}
      data: {"type": "error",     "message": "..."}
    """
    sid, state = _get_or_create_session(req.session_id, req.birth_details)

    user_content = req.message
    if state.get("birth_details") and not state.get("birth_chart"):
        bd = state["birth_details"]
        user_content = (
            f"{req.message}\n\n"
            f"[My birth details: date={bd['date']}, time={bd['time']}, place={bd['place']}]"
        )

    state["messages"].append(HumanMessage(content=user_content))

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            graph = build_graph()

            async for event in graph.astream_events(state, version="v2"):
                kind = event.get("event", "")
                data = event.get("data", {})

                # Stream text tokens
                if kind == "on_chat_model_stream":
                    chunk = data.get("chunk")
                    if chunk and hasattr(chunk, "content"):
                        content = chunk.content
                        if isinstance(content, str) and content:
                            payload = json.dumps({"type": "token", "content": content})
                            yield f"data: {payload}\n\n"
                        elif isinstance(content, list):
                            for block in content:
                                if isinstance(block, dict) and block.get("type") == "text":
                                    payload = json.dumps({"type": "token", "content": block["text"]})
                                    yield f"data: {payload}\n\n"

                # Tool call started
                elif kind == "on_tool_start":
                    name = event.get("name", "tool")
                    payload = json.dumps({"type": "tool_call", "name": name, "status": "calling"})
                    yield f"data: {payload}\n\n"

                # Tool call finished
                elif kind == "on_tool_end":
                    name = event.get("name", "tool")
                    payload = json.dumps({"type": "tool_call", "name": name, "status": "done"})
                    yield f"data: {payload}\n\n"

            # Persist final state
            # (We re-invoke to get the final state object synchronously)
            final = graph.invoke(state)
            _sessions[sid] = final

            done_payload = json.dumps({"type": "done", "session_id": sid})
            yield f"data: {done_payload}\n\n"

        except Exception as e:
            logger.exception("Streaming error")
            err_payload = json.dumps({"type": "error", "message": str(e)})
            yield f"data: {err_payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
