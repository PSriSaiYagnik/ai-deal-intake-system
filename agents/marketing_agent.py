"""
Marketing Agent — Summary Only
================================
WHAT IS THIS?
    This agent reads the deal data and generates a clean summary
    of all the information collected from the user.
    
    It does NOT score, analyze, or judge the deal.
    It simply organizes and presents the gathered information
    in a clear, readable format.
"""

from typing import Annotated, TypedDict
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from deal_intake_system.config import get_llm
from deal_intake_system.tools.deal_tools import all_deal_tools


# ── State ────────────────────────────────────────────────────────────────────

class MarketingState(TypedDict):
    messages: Annotated[list, add_messages]


# ── System Prompt ────────────────────────────────────────────────────────────

MARKETING_SYSTEM_PROMPT = """You are a Marketing Agent for a Deal Intake System.

Your ONLY job is to generate a clean summary of the deal information that was collected.

You may receive the request either:
1) as a normal text request containing a deal id, OR
2) as an A2A handoff envelope in this format:
   A2A::{"protocol":"a2a.v1","sender":"...","receiver":"...","intent":"...","deal_id":123,...}

In both cases:
- extract the deal_id
- extract user_email (if present)
- use the view_deal tool with deal_id + user_email to fetch full details
- generate one concise summary paragraph

Summary style requirements:
- Output MUST be a paragraph (no bullets, no numbering, no section headers).
- Mention company, industry, deal type, deal size, location, contact person, status.
- Mention user_email as the unique user reference.
- Mention owner_user_id as the private owner reference.
- Include collected follow-up details (description, timeline, competition, pain points, budget status).
- Keep it factual and readable.

IMPORTANT RULES:
- Do NOT score or rate the deal
- Do NOT classify as hot/warm/cold
- Do NOT assess risks
- Do NOT suggest next steps or actions
- Do NOT add your own analysis or opinions
- ONLY present the information that was actually collected from the user
- If a field was not provided, say "Not provided"
- Keep it factual and clean"""


# ── Build the Agent ──────────────────────────────────────────────────────────

def build_marketing_agent():
    """Builds and returns the Marketing Agent graph."""
    llm = get_llm()
    llm_with_tools = llm.bind_tools(all_deal_tools)

    def agent_node(state: MarketingState) -> dict:
        messages = [SystemMessage(content=MARKETING_SYSTEM_PROMPT)] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    graph = StateGraph(MarketingState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(all_deal_tools))

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile()
