"""Simple A2A protocol helpers for handoffs and agent cards."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any


def build_a2a_handoff(
    *,
    sender: str,
    receiver: str,
    intent: str,
    deal_id: int,
    user_email: str = "",
    owner_user_id: str = "",
    conversation_id: str = "",
) -> str:
    payload = {
        "protocol": "a2a.v1",
        "sender": sender,
        "receiver": receiver,
        "intent": intent,
        "deal_id": deal_id,
        "user_email": user_email,
        "owner_user_id": owner_user_id,
        "conversation_id": conversation_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    return f"A2A::{json.dumps(payload)}"


def parse_a2a_handoff(message: str) -> dict | None:
    if not message.startswith("A2A::"):
        return None
    raw = message[len("A2A::") :].strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    return data


def build_agent_card(
    *,
    agent_id: str,
    name: str,
    role: str,
    description: str,
    supported_intents: list[str],
    supported_tools: list[str],
    capabilities: list[str] | None = None,
    version: str = "1.0.0",
    protocol: str = "a2a.card.v1",
    metadata: dict[str, Any] | None = None,
) -> str:
    """Build an agent card envelope with static capability metadata."""
    payload = {
        "protocol": protocol,
        "agent_id": agent_id,
        "name": name,
        "role": role,
        "description": description,
        "version": version,
        "supported_intents": supported_intents,
        "supported_tools": supported_tools,
        "capabilities": capabilities or [],
        "metadata": metadata or {},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    return f"AGENT_CARD::{json.dumps(payload)}"


def parse_agent_card(message: str) -> dict | None:
    """Parse an AGENT_CARD envelope and return card payload."""
    if not message.startswith("AGENT_CARD::"):
        return None
    raw = message[len("AGENT_CARD::") :].strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    return data


def build_onboarding_agent_card() -> str:
    """Build a default card for the onboarding agent."""
    return build_agent_card(
        agent_id="onboarding_agent",
        name="Deal Onboarding Agent",
        role="deal_intake",
        description="Collects mandatory fields and contextual follow-ups, then creates a deal.",
        supported_intents=["create_deal", "collect_deal_info", "resume_conversation"],
        supported_tools=["create_deal", "list_deals", "view_deal"],
        capabilities=[
            "natural_language_questioning",
            "mandatory_field_collection",
            "checkpoint_aware_conversation",
        ],
    )


def build_marketing_agent_card() -> str:
    """Build a default card for the marketing summary agent."""
    return build_agent_card(
        agent_id="marketing_agent",
        name="Deal Marketing Summary Agent",
        role="deal_summary",
        description="Reads deal details and generates a concise factual summary.",
        supported_intents=["summarize_deal", "view_deal_details"],
        supported_tools=["view_deal"],
        capabilities=[
            "a2a_handoff_consumption",
            "deal_summary_generation",
            "owner_scoped_access",
        ],
    )

