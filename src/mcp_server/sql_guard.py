# src/mcp_server/sql_guard.py
"""
Validation for the `run_sql` MCP tool.

Defense in depth — the string checks here catch the obvious cases and give the
model a clear error message, but the real guarantee comes from the database:
`run_sql` executes inside a READ ONLY transaction with a statement timeout, so
even a query that slips past these checks cannot write.
"""

from __future__ import annotations

import re

MAX_ROWS = 1000
DEFAULT_ROWS = 100

_LINE_COMMENT = re.compile(r"--[^\n]*")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_ALLOWED_START = re.compile(r"^(SELECT|WITH)\b", re.IGNORECASE)


class UnsafeSQLError(ValueError):
    """Raised when a query is rejected before it reaches the database."""


def clamp_limit(limit: object) -> int:
    try:
        n = int(limit)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        n = DEFAULT_ROWS
    return max(1, min(n, MAX_ROWS))


def prepare_readonly_sql(sql: str, limit: object = DEFAULT_ROWS) -> str:
    """
    Validate a user/model-supplied query and wrap it so the row cap is always
    enforced, even if the query carries its own (larger) LIMIT.

    Returns the SQL to execute. Raises UnsafeSQLError if the query is rejected.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise UnsafeSQLError("Query is empty.")

    cleaned = _BLOCK_COMMENT.sub(" ", sql)
    cleaned = _LINE_COMMENT.sub(" ", cleaned).strip()
    cleaned = cleaned.rstrip(";").strip()

    if ";" in cleaned:
        raise UnsafeSQLError("Only a single statement is allowed (found ';').")
    if not _ALLOWED_START.match(cleaned):
        raise UnsafeSQLError("Only SELECT (or WITH ... SELECT) queries are permitted.")

    return f"SELECT * FROM ({cleaned}) AS _q LIMIT {clamp_limit(limit)}"
