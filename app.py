"""
Deal Intake System — Streamlit Web App
========================================
Run: streamlit run deal_intake_system/app.py
"""

import sys
import os
import uuid
import re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from deal_intake_system.agents.onboarding_agent import build_onboarding_agent
from deal_intake_system.agents.marketing_agent import build_marketing_agent
from deal_intake_system.agents.qualification_agent import build_qualification_agent
from deal_intake_system.protocols.a2a import build_a2a_handoff
from deal_intake_system.database.deal_db import (
    append_chat_checkpoint,
    get_conversation_label,
    get_all_deals,
    get_chat_checkpoints,
    get_deal,
    get_deal_risk_assessment,
    get_deal_summary,
    init_db,
    list_conversation_items,
    save_deal_risk_assessment,
    save_deal_summary,
    set_conversation_label,
)


def normalize_user_email(user_email: str) -> str:
    return (user_email or "").strip().lower()


def is_valid_user_email(user_email: str) -> bool:
    normalized = normalize_user_email(user_email)
    if not normalized:
        return False
    if "@" not in normalized or "." not in normalized.split("@")[-1]:
        return False
    return True


# ── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Deal Intake System",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()


# ── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1.2rem 0;
        border-bottom: 2px solid #3a3a5c;
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        color: #e0e0e0;
        font-size: 2.2rem;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        color: #aaa;
        font-size: 1rem;
    }
    .deal-card {
        background: #1e1e2f;
        border-left: 4px solid #00c853;
        padding: 1rem 1.2rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.8rem;
    }
    .deal-card-title {
        font-weight: 700;
        font-size: 1.1rem;
        color: #ffffff;
    }
    .deal-card-detail {
        color: #cccccc;
        font-size: 0.9rem;
        margin-top: 0.3rem;
        line-height: 1.6;
    }
    .assessment-box {
        background: #1a1a2e;
        border: 1px solid #3a3a5c;
        border-radius: 8px;
        padding: 1.2rem;
        margin-top: 1rem;
        color: #e0e0e0;
        line-height: 1.7;
        white-space: pre-wrap;
    }
    .summary-section {
        background: #1e1e2f;
        border: 1px solid #3a3a5c;
        border-radius: 8px;
        padding: 1.2rem;
        margin-top: 0.5rem;
        color: #e0e0e0;
    }
    .summary-section h4 {
        color: #00c853;
        margin-bottom: 0.5rem;
    }
    .system-info-box {
        background: #1a1a2e;
        border: 1px solid #3a3a5c;
        border-radius: 8px;
        padding: 1.2rem;
        margin-top: 1rem;
        color: #cccccc;
        line-height: 1.7;
    }
    .system-info-box h4 {
        color: #42a5f5;
    }
    .stChatMessage {
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# ── Session State Init ───────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = []
if "onboarding_agent" not in st.session_state:
    st.session_state.onboarding_agent = None
if "deal_created" not in st.session_state:
    st.session_state.deal_created = False
if "created_deal_id" not in st.session_state:
    st.session_state.created_deal_id = None
if "assessment_done" not in st.session_state:
    st.session_state.assessment_done = False
if "assessment_text" not in st.session_state:
    st.session_state.assessment_text = ""
if "risk_done" not in st.session_state:
    st.session_state.risk_done = False
if "risk_text" not in st.session_state:
    st.session_state.risk_text = ""
if "current_page" not in st.session_state:
    st.session_state.current_page = "onboarding"
if "conversation_started" not in st.session_state:
    st.session_state.conversation_started = False
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = f"conv-{uuid.uuid4().hex[:8]}"
if "active_user_email" not in st.session_state:
    st.session_state.active_user_email = ""


# ── Helper Functions ─────────────────────────────────────────────────────────

def get_response_text(result) -> str:
    """Extract the final AI text from agent result."""
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and msg.content and not getattr(msg, "tool_calls", None):
            return msg.content
    return ""


def enforce_email_response_guardrail(response_text: str) -> str:
    active_user_email = normalize_user_email(st.session_state.get("active_user_email", ""))
    if not active_user_email or not response_text:
        return response_text
    found_emails = {
        normalize_user_email(match)
        for match in re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", response_text)
    }
    if not found_emails:
        return response_text
    disallowed_emails = {email for email in found_emails if email != active_user_email}
    if not disallowed_emails:
        return response_text
    return (
        f"Access denied for privacy. You can only view deals for `{active_user_email}` "
        "in this session."
    )


def check_deal_created(result) -> bool:
    """Check if the agent called create_deal tool in this turn."""
    for msg in result["messages"]:
        if isinstance(msg, AIMessage) and hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                if tc["name"] == "create_deal":
                    return True
    return False


def _rebuild_agent_messages_from_chat() -> list:
    rebuilt = [HumanMessage(content="I want to create a new deal.")]
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            rebuilt.append(HumanMessage(content=msg["content"]))
        else:
            rebuilt.append(AIMessage(content=msg["content"]))
    return rebuilt


def get_scoped_deals() -> list:
    active_user_email = normalize_user_email(st.session_state.get("active_user_email", ""))
    if not is_valid_user_email(active_user_email):
        return []
    return [d for d in get_all_deals() if normalize_user_email(d.user_email) == active_user_email]


def apply_active_email_tool_guardrail() -> None:
    try:
        from deal_intake_system.tools import deal_tools as deal_tools_module
        deal_tools_module.set_active_user_email(st.session_state.get("active_user_email", ""))
    except Exception:
        # If tool module is unavailable, the app still works with prompt-level constraints.
        pass


def load_conversation(conversation_id: str):
    saved = get_chat_checkpoints(conversation_id)
    apply_active_email_tool_guardrail()
    st.session_state.onboarding_agent = build_onboarding_agent()
    st.session_state.messages = saved
    st.session_state.agent_messages = _rebuild_agent_messages_from_chat()
    st.session_state.conversation_id = conversation_id
    st.session_state.conversation_started = len(saved) > 0
    st.session_state.deal_created = False
    st.session_state.created_deal_id = None
    st.session_state.assessment_done = False
    st.session_state.assessment_text = ""
    st.session_state.risk_done = False
    st.session_state.risk_text = ""


def start_conversation():
    """Start the onboarding conversation."""
    apply_active_email_tool_guardrail()
    agent = build_onboarding_agent()
    st.session_state.onboarding_agent = agent

    initial_messages = [HumanMessage(content="I want to create a new deal.")]
    if is_valid_user_email(st.session_state.active_user_email):
        initial_messages.append(
            HumanMessage(
                content=(
                    f"My user email is {normalize_user_email(st.session_state.active_user_email)}. "
                    "Use this email as user_email for this deal."
                )
            )
        )
    result = agent.invoke({"messages": initial_messages})
    response = enforce_email_response_guardrail(get_response_text(result))

    st.session_state.agent_messages = result["messages"]
    st.session_state.messages.append({"role": "assistant", "content": response})
    append_chat_checkpoint(
        st.session_state.conversation_id,
        "assistant",
        response,
        user_email=st.session_state.active_user_email,
    )
    st.session_state.conversation_started = True


def send_message(user_input: str):
    """Send user message to the onboarding agent and get response."""
    apply_active_email_tool_guardrail()
    if st.session_state.onboarding_agent is None:
        st.session_state.onboarding_agent = build_onboarding_agent()

    active_user_email = normalize_user_email(st.session_state.get("active_user_email", ""))
    found_emails = {
        normalize_user_email(match)
        for match in re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", user_input or "")
    }
    cross_scope_emails = {email for email in found_emails if email != active_user_email}
    if active_user_email and cross_scope_emails:
        blocked_response = (
            f"Access denied for privacy. You can only query deals for `{active_user_email}` "
            "in this session."
        )
        st.session_state.messages.append({"role": "user", "content": user_input})
        append_chat_checkpoint(
            st.session_state.conversation_id,
            "user",
            user_input,
            user_email=st.session_state.active_user_email,
        )
        st.session_state.messages.append({"role": "assistant", "content": blocked_response})
        append_chat_checkpoint(
            st.session_state.conversation_id,
            "assistant",
            blocked_response,
            user_email=st.session_state.active_user_email,
        )
        return

    st.session_state.messages.append({"role": "user", "content": user_input})
    append_chat_checkpoint(
        st.session_state.conversation_id,
        "user",
        user_input,
        user_email=st.session_state.active_user_email,
    )

    st.session_state.agent_messages.append(HumanMessage(content=user_input))

    result = st.session_state.onboarding_agent.invoke(
        {"messages": st.session_state.agent_messages}
    )

    response = enforce_email_response_guardrail(get_response_text(result))
    st.session_state.agent_messages = result["messages"]
    st.session_state.messages.append({"role": "assistant", "content": response})
    append_chat_checkpoint(
        st.session_state.conversation_id,
        "assistant",
        response,
        user_email=st.session_state.active_user_email,
    )

    if check_deal_created(result):
        all_deals = get_all_deals()
        if all_deals:
            st.session_state.deal_created = True
            created_deal = all_deals[-1]
            st.session_state.created_deal_id = created_deal.id


def run_assessment(deal_id: int):
    """Run marketing and qualification agents for summary + risk analysis."""
    apply_active_email_tool_guardrail()
    marketing_agent = build_marketing_agent()
    qualification_agent = build_qualification_agent()
    selected_deal = get_deal(deal_id)
    if not selected_deal:
        st.session_state.assessment_text = "Deal not found."
        st.session_state.assessment_done = True
        st.session_state.risk_text = "Deal not found."
        st.session_state.risk_done = True
        return
    a2a_message = build_a2a_handoff(
        sender="onboarding_agent",
        receiver="marketing_agent",
        intent="summarize_deal",
        deal_id=deal_id,
        user_email=selected_deal.user_email,
        owner_user_id=selected_deal.owner_user_id,
        conversation_id=st.session_state.get("conversation_id", ""),
    )
    result = marketing_agent.invoke({
        "messages": [HumanMessage(content=a2a_message)]
    })
    assessment = enforce_email_response_guardrail(get_response_text(result))
    st.session_state.assessment_text = assessment
    st.session_state.assessment_done = True
    save_deal_summary(deal_id, assessment)

    qualification_message = build_a2a_handoff(
        sender="onboarding_agent",
        receiver="qualification_agent",
        intent="assess_risk",
        deal_id=deal_id,
        user_email=selected_deal.user_email,
        owner_user_id=selected_deal.owner_user_id,
        conversation_id=st.session_state.get("conversation_id", ""),
    )
    qualification_result = qualification_agent.invoke({
        "messages": [HumanMessage(content=qualification_message)]
    })
    risk_text = enforce_email_response_guardrail(get_response_text(qualification_result))
    st.session_state.risk_text = risk_text
    st.session_state.risk_done = True
    save_deal_risk_assessment(deal_id, risk_text)


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### Access")
    user_email_input = st.text_input(
        "Your email (unique user ID)",
        value=st.session_state.active_user_email,
        placeholder="e.g., saiyagnik007@gmail.com",
        help="Deals are scoped to this email.",
    )
    normalized_input = normalize_user_email(user_email_input)
    if normalized_input != st.session_state.active_user_email:
        st.session_state.active_user_email = normalized_input
        # Email scope changed: reset chat context to prevent cross-email leakage.
        st.session_state.conversation_id = f"conv-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.session_state.agent_messages = []
        st.session_state.onboarding_agent = None
        st.session_state.conversation_started = False
        st.session_state.deal_created = False
        st.session_state.created_deal_id = None
        st.session_state.assessment_done = False
        st.session_state.assessment_text = ""
        st.session_state.risk_done = False
        st.session_state.risk_text = ""
        st.rerun()
    if st.session_state.active_user_email and not is_valid_user_email(st.session_state.active_user_email):
        st.warning("Enter a valid email to access your deals.")
    st.markdown("---")

    st.markdown("### Conversation")
    current_label = get_conversation_label(st.session_state.conversation_id)
    current_display = f"{current_label} ({st.session_state.conversation_id})" if current_label else st.session_state.conversation_id
    st.caption(f"Current: `{current_display}`")

    new_label = st.text_input(
        "Name this checkpoint",
        value=current_label,
        placeholder="e.g., Kalyan Gold Deal",
    )
    if st.button("Save Name", use_container_width=True):
        set_conversation_label(
            st.session_state.conversation_id,
            new_label,
            user_email=st.session_state.active_user_email,
        )
        st.rerun()

    saved_conversations = (
        list_conversation_items(st.session_state.active_user_email)
        if is_valid_user_email(st.session_state.active_user_email)
        else []
    )
    saved_conversation_ids = [item["conversation_id"] for item in saved_conversations]
    label_map = {item["conversation_id"]: (item["label"] or item["conversation_id"]) for item in saved_conversations}

    selected_conversation = st.selectbox(
        "Resume checkpoint",
        options=[""] + saved_conversation_ids,
        format_func=lambda x: "Select a saved conversation..." if x == "" else f"{label_map.get(x, x)} ({x})",
    )
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Load", use_container_width=True, disabled=(selected_conversation == "")):
            load_conversation(selected_conversation)
            st.rerun()
    with col_b:
        if st.button("New ID", use_container_width=True):
            st.session_state.conversation_id = f"conv-{uuid.uuid4().hex[:8]}"
            st.session_state.messages = []
            st.session_state.agent_messages = []
            st.session_state.conversation_started = False
            st.session_state.deal_created = False
            st.session_state.created_deal_id = None
            st.session_state.assessment_done = False
            st.session_state.assessment_text = ""
            st.session_state.risk_done = False
            st.session_state.risk_text = ""
            st.rerun()

    st.markdown("---")
    st.markdown("### Navigation")

    if st.button("New Deal (Chat)", use_container_width=True,
                 type="primary" if st.session_state.current_page == "onboarding" else "secondary"):
        st.session_state.current_page = "onboarding"
        st.rerun()

    if st.button("All Deals", use_container_width=True,
                 type="primary" if st.session_state.current_page == "deals" else "secondary"):
        st.session_state.current_page = "deals"
        st.rerun()

    if st.button("Deal Summary", use_container_width=True,
                 type="primary" if st.session_state.current_page == "assessment" else "secondary"):
        st.session_state.current_page = "assessment"
        st.rerun()

    if st.button("Summary", use_container_width=True,
                 type="primary" if st.session_state.current_page == "summary" else "secondary"):
        st.session_state.current_page = "summary"
        st.rerun()

    st.markdown("---")
    st.markdown("### System Info")
    st.markdown(f"**Your Deals:** {len(get_scoped_deals())}")
    st.markdown("**LLM:** OpenAI gpt-4o-mini")
    st.markdown("**Pattern:** ReAct (LangGraph)")

    st.markdown("---")
    if st.button("Reset Everything", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1: ONBOARDING CHAT
# ══════════════════════════════════════════════════════════════════════════════

if st.session_state.current_page == "onboarding":
    st.markdown("""
    <div class="main-header">
        <h1>Deal Intake System</h1>
        <p>Chat with the Onboarding Agent to create a new deal</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("**How it works:** The agent will ask you questions one by one about "
                     "the deal — company, industry, deal type, size, etc. After the basic info, "
                     "it asks follow-up questions specific to your deal type (Land, Gold, Real Estate, etc.)")

    st.markdown("---")

    if not st.session_state.conversation_started:
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            if st.button("Start New Deal Onboarding", type="primary", use_container_width=True):
                start_conversation()
                st.rerun()
    else:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if st.session_state.deal_created:
            st.success("Deal created successfully!")

            col1, col2 = st.columns(2)
            with col1:
                if st.button("Generate Deal Summary", type="primary", use_container_width=True):
                    st.session_state.current_page = "assessment"
                    st.rerun()
            with col2:
                if st.button("View Full Report", use_container_width=True):
                    st.session_state.current_page = "summary"
                    st.rerun()

        if not st.session_state.deal_created:
            if user_input := st.chat_input("Type your answer here..."):
                send_message(user_input)
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2: ALL DEALS
# ══════════════════════════════════════════════════════════════════════════════

elif st.session_state.current_page == "deals":
    st.markdown("""
    <div class="main-header">
        <h1>All Deals</h1>
        <p>View all deals for your current email</p>
    </div>
    """, unsafe_allow_html=True)
    if st.session_state.active_user_email:
        st.caption(f"Active email scope: `{st.session_state.active_user_email}`")

    all_deals = get_scoped_deals()

    if not all_deals:
        st.info("No deals for this email yet. Go to 'New Deal (Chat)' to create one.")
    else:
        total_value = sum(d.deal_size for d in all_deals)
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Deals", len(all_deals))
        col2.metric("Total Value", f"${total_value:,.0f}")
        col3.metric("Latest Deal", f"#{all_deals[-1].id}")

        st.markdown("---")

        for deal in all_deals:
            with st.expander(f"{deal.company_name} | {deal.deal_type} | ${deal.deal_size:,.0f}", expanded=False):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Basic Information**")
                    st.write(f"**Company:** {deal.company_name}")
                    st.write(f"**User Email:** {deal.user_email}")
                    st.write(f"**Owner User ID:** {deal.owner_user_id}")
                    st.write(f"**Industry:** {deal.industry}")
                    st.write(f"**Deal Type:** {deal.deal_type}")
                    st.write(f"**Deal Size:** ${deal.deal_size:,.2f}")
                    st.write(f"**Location:** {deal.geography}")
                    st.write(f"**Contact:** {deal.contact_person}")
                    st.write(f"**Status:** {deal.status}")
                with col2:
                    st.markdown("**Deal Details**")
                    st.write(f"**Description:** {deal.deal_description or 'Not provided'}")
                    st.write(f"**Timeline:** {deal.timeline or 'Not provided'}")
                    st.write(f"**Competition:** {deal.competition or 'Not provided'}")
                    st.write(f"**Pain Points:** {deal.pain_points or 'Not provided'}")
                    st.write(f"**Budget Confirmed:** {'Yes' if deal.budget_confirmed else 'No'}")
                    st.write(f"**Created At:** {deal.created_at}")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 3: DEAL ASSESSMENT (Marketing Agent)
# ══════════════════════════════════════════════════════════════════════════════

elif st.session_state.current_page == "assessment":
    st.markdown("""
    <div class="main-header">
        <h1>Deal Summary</h1>
        <p>Marketing Agent generates a clean summary of all collected deal information</p>
    </div>
    """, unsafe_allow_html=True)
    if st.session_state.active_user_email:
        st.caption(f"Active email scope: `{st.session_state.active_user_email}`")

    all_deals = get_scoped_deals()

    if not all_deals:
        st.info("No deals for this email yet. Create a deal first in 'New Deal (Chat)'.")
    else:
        selected_idx = st.selectbox(
            "Select a deal:",
            options=list(range(len(all_deals))),
            format_func=lambda i: f"{all_deals[i].company_name} ({all_deals[i].deal_type}) • {all_deals[i].created_at}",
        )
        selected_deal_id = all_deals[selected_idx].id

        if st.button("Generate Summary + Risk Analysis", type="primary"):
            with st.spinner("Generating summary and risk analysis..."):
                run_assessment(selected_deal_id)

        if st.session_state.assessment_done:
            deal = get_deal(selected_deal_id)
            db_summary = get_deal_summary(selected_deal_id)
            db_risk = get_deal_risk_assessment(selected_deal_id)

            st.markdown("---")

            col1, col2 = st.columns([1, 2])

            with col1:
                st.markdown("### Deal Info")
                st.markdown(f"""
                <div class="deal-card">
                    <div class="deal-card-title">{deal.company_name}</div>
                    <div class="deal-card-detail">
                        <strong>Type:</strong> {deal.deal_type}<br>
                        <strong>User Email:</strong> {deal.user_email}<br>
                        <strong>Owner User ID:</strong> {deal.owner_user_id}<br>
                        <strong>Size:</strong> ${deal.deal_size:,.0f}<br>
                        <strong>Industry:</strong> {deal.industry}<br>
                        <strong>Location:</strong> {deal.geography}<br>
                        <strong>Contact:</strong> {deal.contact_person}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown("### Deal Summary")
                st.markdown(f"""
                <div class="assessment-box">
                    {db_summary or st.session_state.assessment_text}
                </div>
                """, unsafe_allow_html=True)

                st.markdown("### Risk Analysis")
                st.markdown(f"""
                <div class="assessment-box">
                    {db_risk or st.session_state.risk_text or 'Run analysis to see risk assessment.'}
                </div>
                """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 4: FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

elif st.session_state.current_page == "summary":
    st.markdown("""
    <div class="main-header">
        <h1>Deal Summary Report</h1>
        <p>Complete overview of all gathered information</p>
    </div>
    """, unsafe_allow_html=True)
    if st.session_state.active_user_email:
        st.caption(f"Active email scope: `{st.session_state.active_user_email}`")

    all_deals = get_scoped_deals()

    if not all_deals:
        st.info("No deals for this email yet. Create a deal first.")
    else:
        for deal in all_deals:
            st.markdown(f"## {deal.company_name}")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("""
                <div class="summary-section">
                    <h4>Basic Information</h4>
                </div>
                """, unsafe_allow_html=True)

                info_data = {
                    "Company Name": deal.company_name,
                    "User Email": deal.user_email,
                    "Owner User ID": deal.owner_user_id,
                    "Industry": deal.industry,
                    "Deal Type": deal.deal_type,
                    "Deal Size": f"${deal.deal_size:,.2f}",
                    "Location": deal.geography,
                    "Contact Person": deal.contact_person,
                    "Status": deal.status,
                    "Created At": deal.created_at,
                }
                for key, val in info_data.items():
                    st.write(f"**{key}:** {val}")

            with col2:
                st.markdown("""
                <div class="summary-section">
                    <h4>Deal Details (Follow-up)</h4>
                </div>
                """, unsafe_allow_html=True)

                detail_data = {
                    "Description": deal.deal_description or "Not provided",
                    "Timeline": deal.timeline or "Not provided",
                    "Competition": deal.competition or "Not provided",
                    "Client Need": deal.pain_points or "Not provided",
                    "Budget Status": "Confirmed" if deal.budget_confirmed else "Not confirmed",
                }
                for key, val in detail_data.items():
                    st.write(f"**{key}:** {val}")

            if st.session_state.assessment_done:
                st.markdown("### Deal Summary (by Marketing Agent)")
                st.markdown(get_deal_summary(deal.id) or st.session_state.assessment_text)
                st.markdown("### Risk Analysis (by Qualification Agent)")
                st.markdown(get_deal_risk_assessment(deal.id) or st.session_state.risk_text)

            st.markdown("---")

        st.markdown("""
        <div class="system-info-box">
            <h4>System Information</h4>
            <p>
                <strong>Agents Used:</strong> Onboarding Agent, Marketing Agent<br>
                <strong>Tools Used:</strong> create_deal, view_deal, list_deals<br>
                <strong>LLM:</strong> OpenAI gpt-4o-mini<br>
                <strong>Connection:</strong> API Connection (ReAct Pattern via LangGraph)
            </p>
        </div>
        """, unsafe_allow_html=True)
