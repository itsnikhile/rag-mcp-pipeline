"""
Regression tests for VectorStore SQL construction (no database needed).

_dense_search used to pass fewer parameters than its SQL had placeholders and
emitted `AND source_id = ...` without a WHERE, so every search failed.
These tests render the SQL the way psycopg2 does (pyformat) to catch that.
"""

from unittest.mock import MagicMock

import pytest

pytest.importorskip("psycopg2")
pytest.importorskip("openai")

from src.rag.vector_store import VectorStore  # noqa: E402


def _store_with_cursor(rows=None):
    cur = MagicMock()
    cur.fetchall.return_value = rows or []
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value = cur
    store = VectorStore.__new__(VectorStore)
    store._get_conn = lambda: conn
    return store, cur


def _render(cur):
    sql, params = cur.execute.call_args.args
    return sql % {k: repr(v) for k, v in params.items()}  # raises if misaligned


@pytest.mark.parametrize("source_filter", [None, "orders_2026"])
def test_dense_search_sql_params_align(source_filter):
    store, cur = _store_with_cursor()
    store._dense_search([0.1, 0.2], top_k=3, source_filter=source_filter)
    rendered = _render(cur)
    assert "LIMIT 3" in rendered
    if source_filter:
        assert "WHERE source_id = 'orders_2026'" in rendered
    else:
        assert "WHERE" not in rendered


def test_dense_search_maps_rows():
    rows = [
        {"chunk_id": "a", "content": "x", "metadata": None, "source_id": "s", "score": 0.9},
        {"chunk_id": "b", "content": "y", "metadata": {"k": 1}, "source_id": "s", "score": 0.5},
    ]
    store, _ = _store_with_cursor(rows)
    results = store._dense_search([0.0], top_k=2, source_filter=None)
    assert [r.rank for r in results] == [1, 2]
    assert results[0].metadata == {}
