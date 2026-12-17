# src/mcp_server/server.py
"""
MCP (Model Context Protocol) server exposing data tools for Claude Code.
Tools: search_data, get_context, query_schema, profile_dataset, run_sql
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from typing import Any

import psycopg2
import psycopg2.extras
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from src.cleaning.profiler import DataProfiler
from src.mcp_server.sql_guard import UnsafeSQLError, clamp_limit, prepare_readonly_sql
from src.rag.vector_store import VectorStore

logger = logging.getLogger(__name__)

app = Server("rag-data-server")


# ── DEPENDENCY INITIALIZATION ────────────────────────────────────────────────
def get_vector_store() -> VectorStore:
    return VectorStore(
        connection_string=os.environ["DATABASE_URL"],
        openai_api_key=os.environ["OPENAI_API_KEY"],
    )


def get_profiler() -> DataProfiler:
    return DataProfiler()


SQL_TIMEOUT_MS = int(os.environ.get("MCP_SQL_TIMEOUT_MS", "15000"))


@contextmanager
def db_cursor(readonly: bool = True, dict_rows: bool = True):
    """
    Open a connection, yield a cursor, and always close the connection.
    Read-only by default: Postgres rejects any write inside the transaction,
    and a statement timeout stops runaway queries from the model.
    """
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    try:
        conn.set_session(readonly=readonly)
        factory = psycopg2.extras.RealDictCursor if dict_rows else None
        with conn.cursor(cursor_factory=factory) as cur:
            cur.execute("SET LOCAL statement_timeout = %s", [SQL_TIMEOUT_MS])
            yield cur
        conn.rollback()  # nothing to commit; end the read-only transaction
    finally:
        conn.close()


# ── TOOL DEFINITIONS ─────────────────────────────────────────────────────────
@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="search_data",
            description=(
                "Search the indexed data using semantic similarity and keyword matching. "
                "Returns the most relevant data chunks for a given query. "
                "Use this to find relevant records, documents, or context."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural language search query"},
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return (default: 5)",
                        "default": 5,
                    },
                    "source_filter": {
                        "type": "string",
                        "description": "Filter results to a specific data source ID (optional)",
                    },
                    "hybrid": {
                        "type": "boolean",
                        "description": "Use hybrid search (dense + BM25). Default: true",
                        "default": True,
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="get_context",
            description=(
                "Get rich context for a specific entity or topic. "
                "Retrieves all relevant chunks and assembles them into a coherent context block. "
                "Best for: understanding a specific record, entity, or concept in depth."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "The entity, topic, or concept to get context for",
                    },
                    "source_id": {
                        "type": "string",
                        "description": "Specific source document/record ID to retrieve context from",
                    },
                    "max_tokens": {
                        "type": "integer",
                        "description": "Maximum tokens in the assembled context (default: 2000)",
                        "default": 2000,
                    },
                },
                "required": ["topic"],
            },
        ),
        Tool(
            name="query_schema",
            description=(
                "Inspect the schema of available datasets. "
                "Returns column names, data types, null rates, and sample values. "
                "Use this to understand what data is available before querying."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "source_id": {
                        "type": "string",
                        "description": "Source dataset ID to inspect. Leave empty to list all sources.",
                    }
                },
                "required": [],
            },
        ),
        Tool(
            name="profile_dataset",
            description=(
                "Run a full data quality profile on a dataset. "
                "Returns null rates, cardinality, anomalies, duplicates, and quality score. "
                "Use this to assess data quality before using it in analysis."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "source_id": {
                        "type": "string",
                        "description": "The source dataset ID to profile",
                    }
                },
                "required": ["source_id"],
            },
        ),
        Tool(
            name="run_sql",
            description=(
                "Run a read-only SQL query against the data warehouse. "
                "Only SELECT statements are permitted. "
                "Use this for precise analytical queries or aggregations."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "The SELECT SQL query to execute"},
                    "limit": {
                        "type": "integer",
                        "description": "Maximum rows to return (default: 100, max: 1000)",
                        "default": 100,
                    },
                },
                "required": ["sql"],
            },
        ),
    ]


# ── TOOL HANDLERS ─────────────────────────────────────────────────────────────
@app.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:

    if name == "search_data":
        return await _handle_search(arguments)
    elif name == "get_context":
        return await _handle_get_context(arguments)
    elif name == "query_schema":
        return await _handle_query_schema(arguments)
    elif name == "profile_dataset":
        return await _handle_profile_dataset(arguments)
    elif name == "run_sql":
        return await _handle_run_sql(arguments)
    else:
        return [TextContent(type="text", text=f"Unknown tool: {name}")]


async def _handle_search(args: dict) -> list[TextContent]:
    vs = get_vector_store()
    results = vs.search(
        query=args["query"],
        top_k=args.get("top_k", 5),
        source_filter=args.get("source_filter"),
        hybrid=args.get("hybrid", True),
    )

    if not results:
        return [TextContent(type="text", text="No results found for this query.")]

    output = [f"Found {len(results)} results for: '{args['query']}'\n"]
    for r in results:
        output.append(
            f"--- Result {r.rank} (score: {r.score:.4f}) ---\n"
            f"Source: {r.source_id}\n"
            f"Content: {r.content}\n"
            f"Metadata: {json.dumps(r.metadata, indent=2)}\n"
        )

    return [TextContent(type="text", text="\n".join(output))]


async def _handle_get_context(args: dict) -> list[TextContent]:
    vs = get_vector_store()
    topic = args["topic"]
    source_id = args.get("source_id")
    max_tokens = args.get("max_tokens", 2000)

    results = vs.search(query=topic, top_k=10, source_filter=source_id)

    # Assemble context within token budget
    context_parts = []
    token_count = 0
    for r in results:
        chunk_tokens = len(r.content.split())
        if token_count + chunk_tokens > max_tokens:
            break
        context_parts.append(r.content)
        token_count += chunk_tokens

    if not context_parts:
        return [TextContent(type="text", text=f"No context found for: {topic}")]

    context = f"Context for '{topic}' ({token_count} tokens from {len(context_parts)} chunks):\n\n"
    context += "\n\n---\n\n".join(context_parts)

    return [TextContent(type="text", text=context)]


async def _handle_query_schema(args: dict) -> list[TextContent]:
    source_id = args.get("source_id")

    with db_cursor() as cur:
        if source_id:
            cur.execute(
                """
                SELECT c.source_id,
                       COUNT(DISTINCT c.chunk_id)               AS chunk_count,
                       MIN(c.indexed_at)                        AS first_indexed,
                       MAX(c.indexed_at)                        AS last_indexed,
                       ARRAY_AGG(DISTINCT k.key ORDER BY k.key) AS metadata_keys
                FROM rag_chunks c
                LEFT JOIN LATERAL jsonb_object_keys(c.metadata) AS k(key) ON TRUE
                WHERE c.source_id = %s
                GROUP BY c.source_id
                """,
                [source_id],
            )
        else:
            cur.execute("""
                SELECT source_id, COUNT(*) AS chunk_count,
                       MIN(indexed_at) AS first_indexed, MAX(indexed_at) AS last_indexed
                FROM rag_chunks GROUP BY source_id ORDER BY chunk_count DESC
                """)
        rows = cur.fetchall()

    output = json.dumps([dict(r) for r in rows], indent=2, default=str)
    return [TextContent(type="text", text=f"Schema info:\n{output}")]


async def _handle_profile_dataset(args: dict) -> list[TextContent]:
    import pandas as pd

    source_id = args["source_id"]
    with db_cursor(dict_rows=False) as cur:
        cur.execute("SELECT content, metadata FROM rag_chunks WHERE source_id = %s", [source_id])
        rows = cur.fetchall()

    if not rows:
        return [TextContent(type="text", text=f"No data found for source: {source_id}")]

    records = [r[1] for r in rows if r[1]]
    df = pd.json_normalize(records)

    profiler = get_profiler()
    profile = profiler.profile(df, source=source_id)

    return [TextContent(type="text", text=json.dumps(profile.to_dict(), indent=2, default=str))]


async def _handle_run_sql(args: dict) -> list[TextContent]:
    limit = clamp_limit(args.get("limit", 100))
    try:
        sql = prepare_readonly_sql(args.get("sql", ""), limit)
    except UnsafeSQLError as e:
        return [TextContent(type="text", text=f"Error: {e}")]

    try:
        with db_cursor(readonly=True) as cur:
            cur.execute(sql)
            rows = cur.fetchmany(limit)
        output = json.dumps([dict(r) for r in rows], indent=2, default=str)
        return [TextContent(type="text", text=f"{len(rows)} rows returned:\n{output}")]
    except psycopg2.Error as e:
        return [TextContent(type="text", text=f"SQL error: {e.pgerror or e}")]


# ── ENTRYPOINT ───────────────────────────────────────────────────────────────
async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
