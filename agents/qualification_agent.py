"""
Qualification Agent — Risk Analysis
===================================
Generates a practical risk and qualification assessment for a deal.
"""

from typing import Annotated, TypedDict
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from deal_intake_system.config import get_llm
from deal_intake_system.tools.deal_tools import all_deal_tools


class QualificationState(TypedDict):
    messages: Annotated[list, add_messages]


QUALIFICATION_SYSTEM_PROMPT = """You are a Deal Qualification Agent for a Deal Intake System.

Your job: assess deal quality and risk in a practical business format.

You may receive:
1) normal text with deal id, OR
2) A2A envelope:
   A2A::{"protocol":"a2a.v1","sender":"...","receiver":"...","intent":"...","deal_id":123,...}

Process:
- extract deal_id
- extract user_email (if present)
- call view_deal with deal_id + user_email
- use only fetched deal information

Output format (strict):
Risk Score: <0-100>
Risk Level: <Low|Medium|High>
Win Probability: <0-100>%
Top Risks:
- ...
- ...
- ...
Positive Signals:
- ...
- ...
Next Best Actions:
- ...
- ...
Decision: <Pursue|Pursue with Caution|Hold>
Confidence: <0-100>%
One-line rationale: <single sentence>

Rules:
- Be factual, concise, and actionable.
- Do not invent missing facts; state uncertainty via risk/ confidence.
- At least 3 risks and 2 next best actions must be provided.
"""


def build_qualification_agent():
    """Builds and returns the Qualification Agent graph."""
    llm = get_llm(temperature=0.1)
    llm_with_tools = llm.bind_tools(all_deal_tools)

    def agent_node(state: QualificationState) -> dict:
        messages = [SystemMessage(content=QUALIFICATION_SYSTEM_PROMPT)] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    graph = StateGraph(QualificationState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(all_deal_tools))

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile()
