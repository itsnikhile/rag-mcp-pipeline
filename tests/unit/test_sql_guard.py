import pytest

from src.mcp_server.sql_guard import (
    MAX_ROWS,
    UnsafeSQLError,
    clamp_limit,
    prepare_readonly_sql,
)


class TestPrepareReadonlySQL:
    def test_simple_select_is_wrapped_with_limit(self):
        out = prepare_readonly_sql("SELECT * FROM rag_chunks", 50)
        assert out == "SELECT * FROM (SELECT * FROM rag_chunks) AS _q LIMIT 50"

    def test_cte_is_allowed(self):
        out = prepare_readonly_sql("WITH x AS (SELECT 1 AS a) SELECT a FROM x")
        assert out.startswith("SELECT * FROM (WITH x AS")

    def test_trailing_semicolon_is_stripped(self):
        out = prepare_readonly_sql("SELECT 1;  ")
        assert ";" not in out

    def test_user_limit_cannot_exceed_cap(self):
        # An inner LIMIT larger than the cap is still bounded by the outer wrap.
        out = prepare_readonly_sql("SELECT * FROM t LIMIT 1000000", 10)
        assert out.endswith("LIMIT 10")

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT 1; DROP TABLE rag_chunks",
            "select 1;delete from rag_chunks",
            "SELECT 1; -- harmless?\nDROP TABLE x",
        ],
    )
    def test_stacked_statements_rejected(self, sql):
        with pytest.raises(UnsafeSQLError):
            prepare_readonly_sql(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "DROP TABLE rag_chunks",
            "DELETE FROM rag_chunks",
            "UPDATE rag_chunks SET content = ''",
            "-- SELECT\nDROP TABLE x",
            "/* SELECT */ DELETE FROM x",
            "SELECTED_TABLE",  # keyword must be a whole word
            "",
            "   ",
        ],
    )
    def test_non_select_rejected(self, sql):
        with pytest.raises(UnsafeSQLError):
            prepare_readonly_sql(sql)

    def test_leading_comment_before_select_is_ok(self):
        out = prepare_readonly_sql("-- top sources\nSELECT source_id FROM rag_chunks")
        assert "SELECT source_id FROM rag_chunks" in out


class TestClampLimit:
    @pytest.mark.parametrize(
        "given,expected",
        [(5, 5), (0, 1), (-3, 1), (10**9, MAX_ROWS), ("20", 20), (None, 100), ("abc", 100)],
    )
    def test_clamp(self, given, expected):
        assert clamp_limit(given) == expected
