"""
Config — Single place for all settings
========================================
WHAT IS THIS?
    One file that holds ALL configuration.
    Only ONE API key needed: OPENAI_API_KEY.
    
    Change the model here and it changes everywhere in the project.
"""

import os
from pathlib import Path
from dotenv import dotenv_values, load_dotenv
from langchain_openai import ChatOpenAI

# Load .env from deal_intake_system/ folder OR from parent Workfall/ folder
local_env_path = Path(__file__).parent / ".env"
parent_env_path = Path(__file__).parent.parent / ".env"
load_dotenv(local_env_path, override=False)
load_dotenv(parent_env_path, override=False)

# Fallback: read values directly from .env files when env precedence blocks load_dotenv
local_env_values = dotenv_values(local_env_path) if local_env_path.exists() else {}
parent_env_values = dotenv_values(parent_env_path) if parent_env_path.exists() else {}


def _get_env_value(values: dict, key: str):
    """Read env value safely even when file has BOM/hidden chars."""
    if key in values and values.get(key):
        return values.get(key)
    bom_key = f"\ufeff{key}"
    if bom_key in values and values.get(bom_key):
        return values.get(bom_key)
    for existing_key, value in values.items():
        if isinstance(existing_key, str) and existing_key.strip("\ufeff").strip() == key and value:
            return value
    return None

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DATABASE_URL = os.getenv("DATABASE_URL")

if not OPENAI_API_KEY:
    OPENAI_API_KEY = (
        _get_env_value(local_env_values, "OPENAI_API_KEY")
        or _get_env_value(parent_env_values, "OPENAI_API_KEY")
    )

if not DATABASE_URL:
    DATABASE_URL = (
        _get_env_value(local_env_values, "DATABASE_URL")
        or _get_env_value(parent_env_values, "DATABASE_URL")
    )

if not OPENAI_API_KEY or OPENAI_API_KEY.startswith("your-"):
    raise ValueError(
        "OPENAI_API_KEY not set!\n"
        "  Option 1: Edit deal_intake_system/.env and paste your real key\n"
        "  Option 2: Set it in terminal: set OPENAI_API_KEY=sk-your-key-here\n"
        "  Get key from: https://platform.openai.com/api-keys"
    )

if not DATABASE_URL:
    raise ValueError(
        "DATABASE_URL not set!\n"
        "  Add PostgreSQL connection string in deal_intake_system/.env\n"
        "  Example: DATABASE_URL=postgresql://postgres:password@localhost:5432/deal_intake_db"
    )


def get_llm(temperature: float = 0) -> ChatOpenAI:
    """Get an OpenAI LLM instance. Used by all agents."""
    return ChatOpenAI(model="gpt-4o-mini", temperature=temperature)
