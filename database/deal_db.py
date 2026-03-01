"""
PostgreSQL database layer for deals, summaries, and chat checkpoints.
"""

from __future__ import annotations

import os
from typing import Any

import psycopg2
from psycopg2.extras import RealDictCursor

from deal_intake_system.models.deal_model import Deal


def _get_conn():
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL not set. Add it in deal_intake_system/.env")
    return psycopg2.connect(database_url)


def init_db() -> None:
    with _get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS deals (
                    id SERIAL PRIMARY KEY,
                    user_email TEXT NOT NULL DEFAULT '',
                    owner_user_id TEXT NOT NULL DEFAULT '',
                    company_name TEXT NOT NULL,
                    industry TEXT NOT NULL,
                    deal_type TEXT NOT NULL,
                    deal_size DOUBLE PRECISION NOT NULL,
                    geography TEXT NOT NULL,
                    contact_person TEXT NOT NULL,
                    deal_description TEXT NOT NULL DEFAULT '',
                    timeline TEXT NOT NULL DEFAULT '',
                    competition TEXT NOT NULL DEFAULT '',
                    pain_points TEXT NOT NULL DEFAULT '',
                    budget_confirmed BOOLEAN NOT NULL DEFAULT FALSE,
                    status TEXT NOT NULL DEFAULT 'new',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    marketing_strategy TEXT NOT NULL DEFAULT '',
                    target_persona TEXT NOT NULL DEFAULT ''
                );
                """
            )
            cur.execute(
                """
                ALTER TABLE deals
                ADD COLUMN IF NOT EXISTS user_email TEXT NOT NULL DEFAULT '';
                """
            )
            cur.execute(
                """
                ALTER TABLE deals
                ADD COLUMN IF NOT EXISTS owner_user_id TEXT NOT NULL DEFAULT '';
                """
            )
            cur.execute(
                """
                UPDATE deals
                SET user_email = LOWER(TRIM(COALESCE(user_email, '')))
                WHERE user_email IS NOT NULL;
                """
            )
            cur.execute(
                """
                UPDATE deals
                SET user_email = COALESCE(NULLIF(owner_user_id, ''), 'usr_legacy') || '@legacy.local'
                WHERE user_email IS NULL OR user_email = '';
                """
            )
            cur.execute(
                """
                UPDATE deals
                SET owner_user_id = 'usr_' || SUBSTRING(MD5(LOWER(COALESCE(contact_person, 'unknown'))) FROM 1 FOR 10)
                WHERE owner_user_id IS NULL OR owner_user_id = '';
                """
            )
            cur.execute(
                """
                UPDATE deals
                SET user_email = owner_user_id || '@legacy.local'
                WHERE (user_email IS NULL OR user_email = '' OR user_email = 'usr_legacy@legacy.local')
                  AND owner_user_id IS NOT NULL
                  AND owner_user_id <> '';
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_deals_user_email
                ON deals(user_email, id);
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS deal_summaries (
                    id SERIAL PRIMARY KEY,
                    deal_id INTEGER NOT NULL UNIQUE REFERENCES deals(id) ON DELETE CASCADE,
                    summary_text TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS deal_risk_assessments (
                    id SERIAL PRIMARY KEY,
                    deal_id INTEGER NOT NULL UNIQUE REFERENCES deals(id) ON DELETE CASCADE,
                    risk_text TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_checkpoints (
                    id BIGSERIAL PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    turn_no INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_conversations (
                    conversation_id TEXT PRIMARY KEY,
                    user_email TEXT NOT NULL DEFAULT '',
                    label TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                ALTER TABLE chat_conversations
                ADD COLUMN IF NOT EXISTS user_email TEXT NOT NULL DEFAULT '';
                """
            )
            cur.execute(
                """
                INSERT INTO chat_conversations (conversation_id)
                SELECT DISTINCT conversation_id
                FROM chat_checkpoints
                ON CONFLICT (conversation_id) DO NOTHING;
                """
            )
            cur.execute(
                """
                WITH extracted AS (
                    SELECT
                        conversation_id,
                        LOWER((regexp_match(
                            content,
                            '([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,})'
                        ))[1]) AS email,
                        id
                    FROM chat_checkpoints
                    WHERE content ~* '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}'
                ),
                latest_email AS (
                    SELECT DISTINCT ON (conversation_id)
                        conversation_id,
                        email
                    FROM extracted
                    WHERE email IS NOT NULL AND email <> ''
                    ORDER BY conversation_id, id DESC
                )
                UPDATE chat_conversations c
                SET user_email = e.email
                FROM latest_email e
                WHERE c.conversation_id = e.conversation_id
                  AND (c.user_email IS NULL OR c.user_email = '');
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chat_conversations_user_email
                ON chat_conversations(user_email, updated_at DESC);
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chat_checkpoints_conversation
                ON chat_checkpoints(conversation_id, turn_no, id);
                """
            )


def _row_to_deal(row: dict[str, Any]) -> Deal:
    return Deal(
        id=row["id"],
        user_email=row.get("user_email", ""),
        owner_user_id=row.get("owner_user_id", ""),
        company_name=row["company_name"],
        industry=row["industry"],
        deal_type=row["deal_type"],
        deal_size=float(row["deal_size"]),
        geography=row["geography"],
        contact_person=row["contact_person"],
        deal_description=row["deal_description"],
        timeline=row["timeline"],
        competition=row["competition"],
        pain_points=row["pain_points"],
        budget_confirmed=bool(row["budget_confirmed"]),
        status=row["status"],
        created_at=row["created_at"].strftime("%Y-%m-%d %H:%M"),
        marketing_strategy=row["marketing_strategy"],
        target_persona=row["target_persona"],
    )


def add_deal(deal: Deal) -> Deal:
    with _get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                INSERT INTO deals (
                    user_email, owner_user_id, company_name, industry, deal_type, deal_size, geography, contact_person,
                    deal_description, timeline, competition, pain_points, budget_confirmed,
                    status, marketing_strategy, target_persona
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING *;
                """,
                (
                    deal.user_email,
                    deal.owner_user_id,
                    deal.company_name,
                    deal.industry,
                    deal.deal_type,
                    deal.deal_size,
                    deal.geography,
                    deal.contact_person,
                    deal.deal_description,
                    deal.timeline,
                    deal.competition,
                    deal.pain_points,
                    deal.budget_confirmed,
                    deal.status,
                    deal.marketing_strategy,
                    deal.target_persona,
                ),
            )
            row = cur.fetchone()
            if not row:
                raise RuntimeError("Failed to insert deal")
            return _row_to_deal(dict(row))


def get_deal(deal_id: int) -> Deal | None:
    with _get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM deals WHERE id = %s;", (deal_id,))
            row = cur.fetchone()
            return _row_to_deal(dict(row)) if row else None


def get_all_deals() -> list[Deal]:
    with _get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM deals ORDER BY id ASC;")
            rows = cur.fetchall()
            return [_row_to_deal(dict(row)) for row in rows]


def get_deals_by_owner(owner_user_id: str) -> list[Deal]:
    with _get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM deals WHERE owner_user_id = %s ORDER BY id ASC;",
                (owner_user_id,),
            )
            rows = cur.fetchall()
            return [_row_to_deal(dict(row)) for row in rows]


def get_deals_by_user_email(user_email: str) -> list[Deal]:
    normalized_email = user_email.strip().lower()
    with _get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM deals WHERE user_email = %s ORDER BY id ASC;",
                (normalized_email,),
            )
            rows = cur.fetchall()
            return [_row_to_deal(dict(row)) for row in rows]


def get_deal_by_owner(deal_id: int, owner_user_id: str) -> Deal | None:
    with _get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM deals WHERE id = %s AND owner_user_id = %s;",
                (deal_id, owner_user_id),
            )
            row = cur.fetchone()
            return _row_to_deal(dict(row)) if row else None


def get_deal_by_user_email(deal_id: int, user_email: str) -> Deal | None:
    normalized_email = user_email.strip().lower()
    with _get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM deals WHERE id = %s AND user_email = %s;",
                (deal_id, normalized_email),
            )
            row = cur.fetchone()
            return _row_to_deal(dict(row)) if row else None


def update_deal(deal_id: int, **updates) -> Deal | None:
    if not updates:
        return get_deal(deal_id)
    allowed = {
        "company_name",
        "industry",
        "deal_type",
        "deal_size",
        "geography",
        "contact_person",
        "deal_description",
        "timeline",
        "competition",
        "pain_points",
        "budget_confirmed",
        "status",
        "marketing_strategy",
        "target_persona",
        "user_email",
        "owner_user_id",
    }
    fields = [(k, v) for k, v in updates.items() if k in allowed]
    if not fields:
        return get_deal(deal_id)

    set_clause = ", ".join(f"{k} = %s" for k, _ in fields)
    values = [v for _, v in fields] + [deal_id]
    with _get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                f"UPDATE deals SET {set_clause} WHERE id = %s RETURNING *;",
                values,
            )
            row = cur.fetchone()
            return _row_to_deal(dict(row)) if row else None


def save_deal_summary(deal_id: int, summary_text: str) -> None:
    with _get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO deal_summaries (deal_id, summary_text)
                VALUES (%s, %s)
                ON CONFLICT (deal_id)
                DO UPDATE SET
                    summary_text = EXCLUDED.summary_text,
                    updated_at = NOW();
                """,
                (deal_id, summary_text),
            )


def get_deal_summary(deal_id: int) -> str | None:
    with _get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT summary_text FROM deal_summaries WHERE deal_id = %s;",
                (deal_id,),
            )
            row = cur.fetchone()
            return row[0] if row else None


def save_deal_risk_assessment(deal_id: int, risk_text: str) -> None:
    with _get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO deal_risk_assessments (deal_id, risk_text)
                VALUES (%s, %s)
                ON CONFLICT (deal_id)
                DO UPDATE SET
                    risk_text = EXCLUDED.risk_text,
                    updated_at = NOW();
                """,
                (deal_id, risk_text),
            )


def get_deal_risk_assessment(deal_id: int) -> str | None:
    with _get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT risk_text FROM deal_risk_assessments WHERE deal_id = %s;",
                (deal_id,),
            )
            row = cur.fetchone()
            return row[0] if row else None


def append_chat_checkpoint(
    conversation_id: str,
    role: str,
    content: str,
    user_email: str = "",
) -> None:
    normalized_email = user_email.strip().lower()
    with _get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO chat_conversations (conversation_id, user_email)
                VALUES (%s, %s)
                ON CONFLICT (conversation_id) DO NOTHING;
                """,
                (conversation_id, normalized_email),
            )
            if normalized_email:
                cur.execute(
                    """
                    UPDATE chat_conversations
                    SET user_email = %s
                    WHERE conversation_id = %s;
                    """,
                    (normalized_email, conversation_id),
                )
            cur.execute(
                "SELECT COALESCE(MAX(turn_no), 0) FROM chat_checkpoints WHERE conversation_id = %s;",
                (conversation_id,),
            )
            next_turn = int(cur.fetchone()[0]) + 1
            cur.execute(
                """
                INSERT INTO chat_checkpoints (conversation_id, turn_no, role, content)
                VALUES (%s, %s, %s, %s);
                """,
                (conversation_id, next_turn, role, content),
            )
            cur.execute(
                """
                UPDATE chat_conversations
                SET updated_at = NOW()
                WHERE conversation_id = %s;
                """,
                (conversation_id,),
            )


def get_chat_checkpoints(conversation_id: str) -> list[dict[str, str]]:
    with _get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT role, content
                FROM chat_checkpoints
                WHERE conversation_id = %s
                ORDER BY turn_no ASC, id ASC;
                """,
                (conversation_id,),
            )
            rows = cur.fetchall()
            return [{"role": row["role"], "content": row["content"]} for row in rows]


def list_conversations() -> list[str]:
    with _get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT conversation_id
                FROM chat_checkpoints
                GROUP BY conversation_id
                ORDER BY MAX(created_at) DESC;
                """
            )
            return [row[0] for row in cur.fetchall()]


def set_conversation_label(conversation_id: str, label: str, user_email: str = "") -> None:
    clean_label = label.strip()
    normalized_email = user_email.strip().lower()
    with _get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO chat_conversations (conversation_id, label, user_email)
                VALUES (%s, %s, %s)
                ON CONFLICT (conversation_id)
                DO UPDATE SET
                    label = EXCLUDED.label,
                    user_email = CASE
                        WHEN EXCLUDED.user_email <> '' THEN EXCLUDED.user_email
                        ELSE chat_conversations.user_email
                    END,
                    updated_at = NOW();
                """,
                (conversation_id, clean_label, normalized_email),
            )


def get_conversation_label(conversation_id: str) -> str:
    with _get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT label
                FROM chat_conversations
                WHERE conversation_id = %s;
                """,
                (conversation_id,),
            )
            row = cur.fetchone()
            return row[0] if row and row[0] else ""


def list_conversation_items(user_email: str = "") -> list[dict[str, str]]:
    normalized_email = user_email.strip().lower()
    with _get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            if normalized_email:
                cur.execute(
                    """
                    SELECT
                        x.conversation_id,
                        COALESCE(c.label, '') AS label,
                        MAX(x.created_at) AS last_seen
                    FROM chat_checkpoints x
                    LEFT JOIN chat_conversations c
                        ON c.conversation_id = x.conversation_id
                    WHERE c.user_email = %s
                    GROUP BY x.conversation_id, c.label
                    ORDER BY last_seen DESC;
                    """,
                    (normalized_email,),
                )
            else:
                cur.execute(
                    """
                    SELECT
                        x.conversation_id,
                        COALESCE(c.label, '') AS label,
                        MAX(x.created_at) AS last_seen
                    FROM chat_checkpoints x
                    LEFT JOIN chat_conversations c
                        ON c.conversation_id = x.conversation_id
                    GROUP BY x.conversation_id, c.label
                    ORDER BY last_seen DESC;
                    """
                )
            rows = cur.fetchall()
            return [
                {
                    "conversation_id": row["conversation_id"],
                    "label": row["label"] or "",
                }
                for row in rows
            ]
