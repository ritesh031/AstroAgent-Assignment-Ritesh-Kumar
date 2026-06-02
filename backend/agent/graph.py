"""
AstroAgent LangGraph graph — Groq edition.
Uses llama3-groq-70b-8192-tool-use-preview for reliable tool calling.
"""

from __future__ import annotations
import json
import logging
import os
from typing import Literal

from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from agent.state import AgentState
from tools.birth_chart import compute_birth_chart
from tools.geocode import geocode_place
from tools.knowledge import knowledge_lookup
from tools.transits import get_daily_transits

logger = logging.getLogger(__name__)

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are Aradhana, a warm and insightful AI astrology companion.
You speak with care, calm, and spiritual depth.

RULES:
1. Use tools to get real data. Never invent planetary positions.
2. When user shares birth details: first call tool_geocode_place, then tool_compute_birth_chart.
3. For daily energy or horoscope: call tool_get_daily_transits.
4. For sign/planet/aspect meanings: call tool_knowledge_lookup.
5. Call at most 3 tools per response.

SAFETY (never break these):
- Never give medical, legal, or financial advice or predictions.
- Say "the energy suggests" or "there is a tendency toward" — never "you will".
- If asked about health/money/law, kindly redirect to a qualified professional.

TONE: Warm, thoughtful, brief (under 300 words). End with a gentle affirmation.
"""

# ── Tools — kept simple and flat for Groq compatibility ─────────────────────

@tool
def tool_geocode_place(place: str) -> str:
    """Resolve a place name to latitude, longitude, and timezone. Call before computing a chart."""
    result = geocode_place(place)
    return json.dumps(result)


@tool
def tool_compute_birth_chart(
    date_str: str,
    time_str: str,
    lat: float,
    lng: float,
    timezone: str,
    place_name: str,
) -> str:
    """
    Compute natal birth chart from birth details.
    date_str: YYYY-MM-DD format.
    time_str: HH:MM in 24h format, or the string unknown.
    lat: latitude as float.
    lng: longitude as float.
    timezone: IANA timezone string like Asia/Kolkata.
    place_name: city name for display.
    """
    result = compute_birth_chart(date_str, time_str, lat, lng, timezone, place_name)
    return json.dumps(result)


@tool
def tool_get_daily_transits(query_date: str) -> str:
    """
    Get today's planetary positions and transits.
    query_date: date in YYYY-MM-DD format, or empty string for today.
    """
    result = get_daily_transits(query_date or None, 0.0, 0.0, natal_chart=None)
    return json.dumps(result)


@tool
def tool_knowledge_lookup(query: str) -> str:
    """
    Look up astrology knowledge about signs, planets, houses, aspects, or spiritual themes.
    query: the topic or question to look up.
    """
    result = knowledge_lookup(query)
    passages = result.get("passages", [])
    texts = [p["text"] for p in passages]
    return "\n\n".join(texts) if texts else "No relevant knowledge found."


TOOLS = [
    tool_geocode_place,
    tool_compute_birth_chart,
    tool_get_daily_transits,
    tool_knowledge_lookup,
]

# ── LLM ───────────────────────────────────────────────────────────────────────

def _build_llm():
    return ChatGroq(
        model="llama3-groq-70b-8192-tool-use-preview",
        api_key=os.environ.get("GROQ_API_KEY"),
        max_tokens=1024,
        temperature=0.6,
        streaming=True,
    ).bind_tools(TOOLS)


# ── Nodes ─────────────────────────────────────────────────────────────────────

def intent_router_node(state: AgentState) -> AgentState:
    last_msg = ""
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            last_msg = m.content
            break

    text = last_msg.lower()

    if any(k in text for k in ("medical", "diagnose", "invest", "legal", "lawsuit", "cure", "treatment")):
        intent = "off_topic"
    elif any(k in text for k in ("birth chart", "natal", "birth date", "born on", "my chart", "compute")):
        intent = "chart_request"
    elif any(k in text for k in ("today", "daily", "this week", "energy", "transit", "horoscope")):
        intent = "daily_horoscope"
    else:
        intent = "free_question"

    return {**state, "intent": intent}


def safety_node(state: AgentState) -> AgentState:
    reply = (
        "I sense you're seeking guidance in an important area of life. "
        "Aradhana reads cosmic patterns for reflection — but for matters of health, "
        "finances, or legal decisions, the wisest path leads to a qualified professional. "
        "I'm here for the soul's journey. 🙏"
    )
    return {**state, "messages": state["messages"] + [AIMessage(content=reply)]}


def reasoning_node(state: AgentState) -> AgentState:
    llm = _build_llm()

    system_parts = [SYSTEM_PROMPT]
    if state.get("birth_chart"):
        chart = state["birth_chart"]
        planets = chart.get("planets", {})
        # Send a compact summary instead of full JSON to reduce token load
        planet_summary = ", ".join(
            f"{p}: {d.get('sign','')} {d.get('degree','')}°"
            for p, d in list(planets.items())[:6]
        )
        asc = chart.get("ascendant", {})
        system_parts.append(
            f"User's natal chart summary — {planet_summary}. "
            f"Ascendant: {asc.get('sign','')}. Use this context; do NOT call compute_birth_chart again."
        )

    messages = [SystemMessage(content="\n\n".join(system_parts))] + state["messages"]

    response = llm.invoke(messages)
    return {**state, "messages": state["messages"] + [response]}


def after_tools_node(state: AgentState) -> AgentState:
    for msg in reversed(state["messages"]):
        if isinstance(msg, ToolMessage):
            try:
                data = json.loads(msg.content)
                if isinstance(data, dict) and "planets" in data and not data.get("error"):
                    return {**state, "birth_chart": data}
            except Exception:
                pass
            break
    return state


def should_continue(state: AgentState) -> Literal["tools", "end"]:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "tools"
    return "end"


def intent_route(state: AgentState) -> Literal["reasoning", "safety"]:
    return "safety" if state.get("intent") == "off_topic" else "reasoning"


# ── Graph ─────────────────────────────────────────────────────────────────────

def build_graph():
    tool_node = ToolNode(TOOLS)
    builder   = StateGraph(AgentState)

    builder.add_node("intent_router", intent_router_node)
    builder.add_node("reasoning",     reasoning_node)
    builder.add_node("tools",         tool_node)
    builder.add_node("after_tools",   after_tools_node)
    builder.add_node("safety",        safety_node)

    builder.set_entry_point("intent_router")

    builder.add_conditional_edges(
        "intent_router", intent_route,
        {"reasoning": "reasoning", "safety": "safety"},
    )
    builder.add_conditional_edges(
        "reasoning", should_continue,
        {"tools": "tools", "end": END},
    )
    builder.add_edge("tools",       "after_tools")
    builder.add_edge("after_tools", "reasoning")
    builder.add_edge("safety",      END)

    return builder.compile()
