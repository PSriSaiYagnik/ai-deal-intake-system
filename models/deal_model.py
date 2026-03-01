"""
Deal Model — The shape of a Deal in our system
================================================
WHAT IS THIS?
    This defines WHAT a deal looks like — what fields it has, what types they are.
    
    Think of it like a FORM. Before someone fills a form, you design the form:
    - Company Name (text, required)
    - Industry (text, required)
    - Deal Type (text, required)
    - Deal Size (number, required)
    - Location (text, required)
    - Contact Person (text, required)
    
    Pydantic BaseModel does this for us — it validates that the data is correct
    (e.g., deal_size must be a number, not "abc").
"""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class Deal(BaseModel):
    """Represents a single deal in the system."""
    id: int = Field(description="Unique deal ID, auto-generated")
    user_email: str = Field(description="Unique user email used as identity and access scope")
    owner_user_id: str = Field(description="Internal owner user ID (derived from username)")
    company_name: str = Field(description="Name of the company (e.g., Infosys, TCS)")
    industry: str = Field(description="Industry sector (e.g., IT, Healthcare, Finance)")
    deal_type: str = Field(description="Type of deal (e.g., New Business, Renewal, Upsell)")
    deal_size: float = Field(description="Deal value in USD (e.g., 50000.0)")
    geography: str = Field(description="Location / Region / Country (e.g., India, US, Europe)")
    contact_person: str = Field(description="Primary contact name for this deal")

    # These are filled AFTER the onboarding agent asks follow-up questions
    deal_description: str = Field(default="", description="Detailed description of the deal")
    timeline: str = Field(default="", description="Expected timeline (e.g., Q2 2026)")
    competition: str = Field(default="", description="Known competitors for this deal")
    pain_points: str = Field(default="", description="Client's main pain points/challenges")
    budget_confirmed: bool = Field(default=False, description="Has the client confirmed the budget?")

    status: str = Field(default="new", description="Deal status: new, qualified, in_progress, won, lost")
    created_at: str = Field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))

    # Marketing agent fills these
    marketing_strategy: str = Field(default="", description="Suggested marketing approach")
    target_persona: str = Field(default="", description="Ideal buyer persona for this deal")
