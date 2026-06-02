"""
Shared AstroAgent state — passed through every LangGraph node.
"""

from __future__ import annotations

from typing import Any, Optional
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage


class BirthDetails(TypedDict):
    date: str          # YYYY-MM-DD
    time: str          # HH:MM  (24h) or "unknown"
    place: str         # free-text place name
    lat: Optional[float]
    lng: Optional[float]
    timezone: Optional[str]


class AgentState(TypedDict):
    # Conversation
    messages: list[BaseMessage]

    # User profile
    birth_details: Optional[BirthDetails]
    birth_chart: Optional[dict[str, Any]]      # cached natal chart
    session_id: str

    # Routing
    intent: str   # chart_request | daily_horoscope | free_question | off_topic

    # Tool outputs (latest run)
    tool_outputs: dict[str, Any]

    # Streaming token accumulator
    streaming_text: str
