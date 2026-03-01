"""
Deal Tools — The 3 ReAct Tools
================================
WHAT IS THIS?
    These are the 3 tools that the LLM agent can call:
    
    1. create_deal  → Creates a new deal in the database
    2. list_deals   → Shows all deals in the database
    3. view_deal    → Shows details of one specific deal
    
    The LLM reads the tool descriptions (docstrings) and decides 
    WHICH tool to call based on what the user asked.

HOW THE LLM DECIDES:
    User: "Add a new deal for TCS"    → LLM picks create_deal
    User: "Show me all deals"         → LLM picks list_deals
    User: "Tell me about deal #1001"  → LLM picks view_deal
"""

import json
import hashlib
from langchain_core.tools import tool
from deal_intake_system.database.deal_db import (
    add_deal, get_deals_by_user_email, get_deal_by_user_email,
)
from deal_intake_system.models.deal_model import Deal

_ACTIVE_USER_EMAIL = ""


def build_owner_user_id(owner_name: str) -> str:
    normalized = (owner_name or "unknown").strip().lower()
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:10]
    return f"usr_{digest}"


def normalize_user_email(user_email: str) -> str:
    return (user_email or "").strip().lower()


def is_valid_user_email(user_email: str) -> bool:
    normalized = normalize_user_email(user_email)
    if not normalized:
        return False
    if "@" not in normalized or "." not in normalized.split("@")[-1]:
        return False
    return True


def set_active_user_email(user_email: str) -> None:
    """Set session-scoped email guardrail for tool access."""
    global _ACTIVE_USER_EMAIL
    _ACTIVE_USER_EMAIL = normalize_user_email(user_email)


def _get_effective_user_email(requested_user_email: str) -> tuple[str, str]:
    active_user_email = normalize_user_email(_ACTIVE_USER_EMAIL)
    incoming_user_email = normalize_user_email(requested_user_email)
    if active_user_email and is_valid_user_email(active_user_email):
        if incoming_user_email and incoming_user_email != active_user_email:
            return "", "Access denied: cannot access another user's email scope."
        return active_user_email, ""
    if not is_valid_user_email(incoming_user_email):
        return "", "A valid user_email is required (example: name@example.com)."
    return incoming_user_email, ""


# ── Tool 1: Create Deal ─────────────────────────────────────────────────────

@tool
def create_deal(
    company_name: str,
    industry: str,
    deal_type: str,
    deal_size: float,
    contact_person: str,
    user_email: str = "",
    owner_name: str = "",
    location: str = "",
    geography: str = "",
    deal_description: str = "",
    timeline: str = "",
    competition: str = "",
    pain_points: str = "",
    budget_confirmed: bool = False,
) -> str:
    """Create a new deal in the system.
    
    Use this tool when the user wants to create/add/register a new deal.
    
    Required fields: company_name, industry, deal_type, deal_size, location, contact_person.
    User identity: user_email (required unique identity used for access scope).
    Owner identity: owner_name (optional display identity).
    Optional fields: deal_description, timeline, competition, pain_points, budget_confirmed.
    
    Example: create_deal(company_name="TCS", industry="IT", deal_type="New Business", 
             deal_size=500000, location="India", contact_person="Rajesh Kumar")
    """
    effective_location = location or geography
    if not effective_location:
        return json.dumps({
            "success": False,
            "message": "location is required",
        })

    effective_user_email, error_message = _get_effective_user_email(user_email)
    if error_message:
        return json.dumps({
            "success": False,
            "message": error_message,
        })

    owner_user_id = build_owner_user_id(effective_user_email)

    new_deal = Deal(
        id=0,
        user_email=effective_user_email,
        owner_user_id=owner_user_id,
        company_name=company_name,
        industry=industry,
        deal_type=deal_type,
        deal_size=deal_size,
        geography=effective_location,
        contact_person=contact_person,
        deal_description=deal_description,
        timeline=timeline,
        competition=competition,
        pain_points=pain_points,
        budget_confirmed=budget_confirmed,
    )

    saved_deal = add_deal(new_deal)

    return json.dumps({
        "success": True,
        "message": f"Deal #{saved_deal.id} created successfully for {company_name}",
        "user_email": saved_deal.user_email,
        "owner_user_id": saved_deal.owner_user_id,
        "deal": saved_deal.model_dump(),
    }, default=str)


# ── Tool 2: List All Deals ──────────────────────────────────────────────────

@tool
def list_deals(
    user_email: str = "",
    owner_user_id: str = "",
    owner_name: str = "",
    contact_person: str = "",
    location: str = "",
    deal_type: str = "",
    industry: str = "",
    query: str = "",
) -> str:
    """List deals with optional filters across all deals.

    Use this tool for prompts like:
    - "list all Sai deals"
    - "list deals in Bangalore"
    - "show gold deals in India"

    Required identity:
    - user_email: unique user email scope

    Optional filters:
    - owner_user_id: additional internal ID filter (optional)
    - owner_name: additional username-derived filter (optional)
    - contact_person: owner/contact name
    - location: deal location
    - deal_type: type of deal
    - industry: industry
    - query: free text to match company/contact/location/type/industry
    """
    effective_user_email, error_message = _get_effective_user_email(user_email)
    if error_message:
        return json.dumps({
            "success": False,
            "message": error_message,
            "total": 0,
            "deals": [],
        })

    effective_owner_user_id = owner_user_id or (build_owner_user_id(owner_name) if owner_name else "")
    all_deals = get_deals_by_user_email(effective_user_email)
    if effective_owner_user_id:
        all_deals = [d for d in all_deals if d.owner_user_id == effective_owner_user_id]

    if not all_deals:
        return json.dumps({
            "success": True,
            "message": "No deals in the system yet.",
            "total": 0,
            "deals": [],
        })

    filtered_deals = all_deals
    if contact_person:
        filtered_deals = [
            d for d in filtered_deals
            if contact_person.lower() in d.contact_person.lower()
        ]
    if location:
        filtered_deals = [
            d for d in filtered_deals
            if location.lower() in d.geography.lower()
        ]
    if deal_type:
        filtered_deals = [
            d for d in filtered_deals
            if deal_type.lower() in d.deal_type.lower()
        ]
    if industry:
        filtered_deals = [
            d for d in filtered_deals
            if industry.lower() in d.industry.lower()
        ]
    if query:
        q = query.lower()
        filtered_deals = [
            d for d in filtered_deals
            if q in d.company_name.lower()
            or q in d.user_email.lower()
            or q in d.owner_user_id.lower()
            or q in d.contact_person.lower()
            or q in d.geography.lower()
            or q in d.deal_type.lower()
            or q in d.industry.lower()
        ]

    if not filtered_deals:
        return json.dumps({
            "success": True,
            "message": "No deals found for the requested filters.",
            "total": 0,
            "deals": [],
        })

    deals_summary = []
    for deal in filtered_deals:
        deals_summary.append({
            "deal_id": deal.id,
            "user_email": deal.user_email,
            "company_name": deal.company_name,
            "owner_user_id": deal.owner_user_id,
            "industry": deal.industry,
            "deal_type": deal.deal_type,
            "deal_size": deal.deal_size,
            "location": deal.geography,
            "contact_person": deal.contact_person,
            "status": deal.status,
            "created_at": deal.created_at,
        })

    total_value = sum(d.deal_size for d in filtered_deals)

    scope_text = f"user {effective_user_email}"
    return json.dumps({
        "success": True,
        "message": f"Found {len(filtered_deals)} deal(s) for {scope_text} with total value ${total_value:,.2f}",
        "total": len(filtered_deals),
        "total_value": total_value,
        "user_email": effective_user_email,
        "owner_user_id": effective_owner_user_id,
        "deals": deals_summary,
    }, default=str)


# ── Tool 3: View Single Deal ────────────────────────────────────────────────

@tool
def view_deal(
    deal_id: int = 0,
    user_email: str = "",
    owner_user_id: str = "",
    owner_name: str = "",
    company_name: str = "",
    contact_person: str = "",
    location: str = "",
    query: str = "",
) -> str:
    """View the full details of a specific deal by its ID.
    
    Use this tool when the user asks about:
    - a specific deal ID, OR
    - one specific deal by person/location/company/query.

    Required identity:
    - user_email: unique user email scope

    Optional owner filters:
    - owner_user_id
    - owner_name (will be converted to owner_user_id)
    """
    effective_user_email, error_message = _get_effective_user_email(user_email)
    if error_message:
        return json.dumps({
            "success": False,
            "message": error_message,
        })

    effective_owner_user_id = owner_user_id or (build_owner_user_id(owner_name) if owner_name else "")

    if deal_id > 0:
        deal = get_deal_by_user_email(deal_id, effective_user_email)
        if deal and effective_owner_user_id and deal.owner_user_id != effective_owner_user_id:
            deal = None
        if not deal:
            return json.dumps({
                "success": False,
                "message": "Deal not found for the given criteria.",
            })
        return json.dumps({
            "success": True,
            "message": f"Details for deal #{deal.id} — {deal.company_name}",
            "user_email": deal.user_email,
            "owner_user_id": deal.owner_user_id,
            "deal": deal.model_dump(),
        }, default=str)

    if not any([company_name, contact_person, location, query]):
        return json.dumps({
            "success": False,
            "message": "Provide deal_id or at least one filter (company_name/contact_person/location/query).",
        })

    candidates = get_deals_by_user_email(effective_user_email)
    if effective_owner_user_id:
        candidates = [d for d in candidates if d.owner_user_id == effective_owner_user_id]
    if company_name:
        company_name_lc = company_name.lower()
        candidates = [d for d in candidates if company_name_lc in d.company_name.lower()]
    if contact_person:
        contact_person_lc = contact_person.lower()
        candidates = [d for d in candidates if contact_person_lc in d.contact_person.lower()]
    if location:
        location_lc = location.lower()
        candidates = [d for d in candidates if location_lc in d.geography.lower()]
    if query:
        query_lc = query.lower()
        candidates = [
            d for d in candidates
            if query_lc in d.company_name.lower()
            or query_lc in d.contact_person.lower()
            or query_lc in d.geography.lower()
            or query_lc in d.deal_type.lower()
            or query_lc in d.industry.lower()
        ]

    if not candidates:
        return json.dumps({
            "success": False,
            "message": "No deal found for the provided filters.",
        })

    if len(candidates) > 1:
        top_matches = [
            {
                "deal_id": d.id,
                "user_email": d.user_email,
                "company_name": d.company_name,
                "contact_person": d.contact_person,
                "location": d.geography,
                "deal_type": d.deal_type,
                "owner_user_id": d.owner_user_id,
            }
            for d in candidates[:5]
        ]
        return json.dumps({
            "success": False,
            "message": "Multiple deals matched. Please refine filters or provide deal_id.",
            "matches": top_matches,
        }, default=str)

    selected_deal = candidates[0]
    return json.dumps({
        "success": True,
        "message": f"Details for deal #{selected_deal.id} — {selected_deal.company_name}",
        "user_email": selected_deal.user_email,
        "owner_user_id": selected_deal.owner_user_id,
        "deal": selected_deal.model_dump(),
    }, default=str)


# Collect all tools into a list for the agents to use
all_deal_tools = [create_deal, list_deals, view_deal]
