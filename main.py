"""
Deal Intake System — Main Entry Point
=======================================
WHAT IS THIS?
    This is the file you RUN. It does everything in order:
    
    STEP 1: Onboarding Agent talks to you, gathers deal info
            → Asks 6 required fields (company, industry, deal type, etc.)
            → Asks follow-up questions (description, timeline, competition, etc.)
            → Creates the deal using create_deal tool
    
    STEP 2: Marketing Agent analyzes the deal
            → Reads the deal details using view_deal tool
            → Generates a full marketing strategy
    
    STEP 3: SUMMARY
            → Prints a complete summary of everything gathered
            → Shows the deal info, follow-up details, and marketing strategy
            → All in one clean report

HOW TO RUN:
    python -m deal_intake_system.main

    Or from the Workfall folder:
    python deal_intake_system/main.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.messages import HumanMessage
from deal_intake_system.agents.onboarding_agent import build_onboarding_agent
from deal_intake_system.agents.marketing_agent import build_marketing_agent
from deal_intake_system.agents.qualification_agent import build_qualification_agent
from deal_intake_system.database.deal_db import (
    get_all_deals,
    get_deal_risk_assessment,
    init_db,
    save_deal_risk_assessment,
    save_deal_summary,
)
from deal_intake_system.protocols.a2a import build_a2a_handoff


def print_banner(text: str):
    print(f"\n{'═' * 60}")
    print(f"  {text}")
    print(f"{'═' * 60}")


def print_divider():
    print(f"{'─' * 60}")


def get_agent_response(result) -> str:
    """Extract the final text response from agent result."""
    return result["messages"][-1].content


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 1: ONBOARDING — Gather deal info through conversation
# ══════════════════════════════════════════════════════════════════════════════

def run_onboarding():
    """
    Interactive conversation with the Onboarding Agent.
    The agent asks questions one by one, user responds, 
    until all info is gathered and the deal is created.
    """
    print_banner("STEP 1: Deal Onboarding Agent")
    print("  The agent will ask you questions about the new deal.")
    print("  Answer each question to build the deal profile.")
    print("  Type 'quit' at any time to stop.\n")

    onboarding_agent = build_onboarding_agent()

    # Start the conversation — agent will ask the first question
    messages = [HumanMessage(content="I want to create a new deal.")]
    result = onboarding_agent.invoke({"messages": messages})
    response = get_agent_response(result)
    messages = result["messages"]

    print(f"  Agent: {response}\n")

    # Keep the conversation going until the deal is created
    while True:
        user_input = input("  You: ").strip()

        if user_input.lower() in ("quit", "exit", "q"):
            print("\n  [Onboarding cancelled by user]")
            return None

        if not user_input:
            continue

        # Send user's response to the agent and get next question/action
        messages.append(HumanMessage(content=user_input))
        result = onboarding_agent.invoke({"messages": messages})
        response = get_agent_response(result)
        messages = result["messages"]

        print(f"\n  Agent: {response}\n")

        # Check if a deal was created (agent called create_deal tool)
        for msg in result["messages"]:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    if tc["name"] == "create_deal":
                        return get_all_deals()[-1] if get_all_deals() else None

    return None


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 2: MARKETING — Analyze and assess the created deal
# ══════════════════════════════════════════════════════════════════════════════

def run_marketing(deal_id: int, user_email: str = "") -> str:
    """
    Marketing Agent looks at the deal and gives a deal assessment:
    qualification, score, risks, decision maker, next steps.
    This is automatic — no user input needed.
    """
    print_banner("STEP 2: Marketing Agent — Deal Assessment")
    print(f"  Analyzing Deal #{deal_id}...\n")

    marketing_agent = build_marketing_agent()

    a2a_message = build_a2a_handoff(
        sender="onboarding_agent",
        receiver="marketing_agent",
        intent="summarize_deal",
        deal_id=deal_id,
        user_email=user_email,
        conversation_id="cli-session",
    )
    result = marketing_agent.invoke({"messages": [HumanMessage(content=a2a_message)]})

    assessment = get_agent_response(result)
    save_deal_summary(deal_id, assessment)
    print(f"  {assessment}")
    return assessment


def run_qualification(deal_id: int, user_email: str = "") -> str:
    """Qualification Agent evaluates risk and qualification for the deal."""
    print_banner("STEP 3: Qualification Agent — Risk Analysis")
    print(f"  Evaluating Deal #{deal_id}...\n")

    qualification_agent = build_qualification_agent()
    a2a_message = build_a2a_handoff(
        sender="onboarding_agent",
        receiver="qualification_agent",
        intent="assess_risk",
        deal_id=deal_id,
        user_email=user_email,
        conversation_id="cli-session",
    )
    result = qualification_agent.invoke({"messages": [HumanMessage(content=a2a_message)]})
    risk_assessment = get_agent_response(result)
    save_deal_risk_assessment(deal_id, risk_assessment)
    print(f"  {risk_assessment}")
    return risk_assessment


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 3: FINAL SUMMARY — Everything we gathered, in one place
# ══════════════════════════════════════════════════════════════════════════════

def print_summary(deal, deal_assessment: str):
    """
    Prints a complete summary of:
    - All deal information gathered by the Onboarding Agent
    - The deal assessment generated by the Marketing Agent
    """
    print_banner("FINAL SUMMARY — Deal Intake Report")

    # ── Deal Info Section ────────────────────────────────────────────────
    print(f"""
  ┌────────────────────────────────────────────────────────┐
  │  DEAL #{deal.id} — {deal.company_name}
  └────────────────────────────────────────────────────────┘

  ── Basic Information (Gathered by Onboarding Agent) ─────

    Company Name   : {deal.company_name}
    User Email     : {deal.user_email}
    Owner User ID  : {deal.owner_user_id}
    Industry       : {deal.industry}
    Deal Type      : {deal.deal_type}
    Deal Size      : ${deal.deal_size:,.2f}
    Location       : {deal.geography}
    Contact Person : {deal.contact_person}
    Status         : {deal.status}
    Created At     : {deal.created_at}

  ── Deal Details (Follow-up Questions) ───────────────────

    Product/Service: {deal.deal_description or 'Not provided'}
    Target Close   : {deal.timeline or 'Not provided'}
    Competitors    : {deal.competition or 'Not provided'}
    Client Need    : {deal.pain_points or 'Not provided'}
    Budget Status  : {'Confirmed' if deal.budget_confirmed else 'Not confirmed / Under approval'}
""")

    # ── Deal Assessment Section ──────────────────────────────────────────
    print(f"  ── Deal Assessment (Generated by Marketing Agent) ───────\n")
    for line in deal_assessment.split("\n"):
        print(f"    {line}")

    risk_text = get_deal_risk_assessment(deal.id) or "Not generated."
    print(f"\n  ── Risk Analysis (Generated by Qualification Agent) ─────\n")
    for line in risk_text.split("\n"):
        print(f"    {line}")

    # ── Footer ───────────────────────────────────────────────────────────
    print(f"""
  ┌────────────────────────────────────────────────────────┐
  │  SYSTEM INFO                                           │
  │  Agents Used  : Onboarding Agent, Marketing Agent      │
  │  Tools Used   : create_deal, view_deal, list_deals     │
  │  LLM          : OpenAI gpt-4o-mini                     │
  │  Connection   : API Connection (ReAct Pattern)         │
  └────────────────────────────────────────────────────────┘
""")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN — Run everything
# ══════════════════════════════════════════════════════════════════════════════

def main():
    init_db()
    print("\n")
    print("  ██████╗ ███████╗ █████╗ ██╗                                ")
    print("  ██╔══██╗██╔════╝██╔══██╗██║                                ")
    print("  ██║  ██║█████╗  ███████║██║                                ")
    print("  ██║  ██║██╔══╝  ██╔══██║██║                                ")
    print("  ██████╔╝███████╗██║  ██║███████╗                           ")
    print("  ╚═════╝ ╚══════╝╚═╝  ╚═╝╚══════╝                          ")
    print("  ██╗███╗   ██╗████████╗ █████╗ ██╗  ██╗███████╗            ")
    print("  ██║████╗  ██║╚══██╔══╝██╔══██╗██║ ██╔╝██╔════╝            ")
    print("  ██║██╔██╗ ██║   ██║   ███████║█████╔╝ █████╗              ")
    print("  ██║██║╚██╗██║   ██║   ██╔══██║██╔═██╗ ██╔══╝              ")
    print("  ██║██║ ╚████║   ██║   ██║  ██║██║  ██╗███████╗            ")
    print("  ╚═╝╚═╝  ╚═══╝   ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝            ")
    print("  ███████╗██╗   ██╗███████╗████████╗███████╗███╗   ███╗     ")
    print("  ██╔════╝╚██╗ ██╔╝██╔════╝╚══██╔══╝██╔════╝████╗ ████║     ")
    print("  ███████╗ ╚████╔╝ ███████╗   ██║   █████╗  ██╔████╔██║     ")
    print("  ╚════██║  ╚██╔╝  ╚════██║   ██║   ██╔══╝  ██║╚██╔╝██║     ")
    print("  ███████║   ██║   ███████║   ██║   ███████╗██║ ╚═╝ ██║     ")
    print("  ╚══════╝   ╚═╝   ╚══════╝   ╚═╝   ╚══════╝╚═╝     ╚═╝     ")
    print()
    print("  Powered by: LangGraph + OpenAI + ReAct Pattern")
    print("  Agents: Onboarding Agent | Marketing Agent")
    print("  Tools: create_deal | list_deals | view_deal")
    print_divider()

    # ── STEP 1: Onboarding ───────────────────────────────────────────────
    deal = run_onboarding()

    if not deal:
        print("\n  No deal was created. Exiting.")
        return

    print(f"\n  Deal #{deal.id} created successfully!")
    print_divider()

    # ── STEP 2: Deal Assessment ────────────────────────────────────────
    deal_assessment = run_marketing(deal.id, deal.user_email)

    # ── STEP 3: Risk Qualification ───────────────────────────────────────
    run_qualification(deal.id, deal.user_email)

    # ── STEP 4: Final Summary ────────────────────────────────────────────
    print_summary(deal, deal_assessment)

    print("  Thank you for using the Deal Intake System!")
    print(f"{'═' * 60}\n")


if __name__ == "__main__":
    main()
