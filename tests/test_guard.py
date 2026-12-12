import pytest

from yoda.agent.guard import GuardError, check, ensure_limit

OK = [
    "SELECT 1",
    "select a, sum(b) from s.t group by 1 order by 2 desc limit 5",
    "WITH x AS (SELECT * FROM s.t) SELECT count(*) FROM x",
    "SELECT * FROM s.a UNION ALL SELECT * FROM s.b",
    "DESCRIBE s.t",
    "SUMMARIZE s.t",
    "SELECT date_trunc('month', d) m, sum(x) FROM s.t WHERE d >= current_date - INTERVAL 3 MONTH GROUP BY 1",
]
BAD = [
    "INSERT INTO s.t VALUES (1)",
    "UPDATE s.t SET a = 1",
    "DELETE FROM s.t",
    "DROP TABLE s.t",
    "CREATE TABLE x AS SELECT 1",
    "ALTER TABLE s.t ADD COLUMN z INT",
    "COPY s.t TO 'out.csv'",
    "ATTACH 'other.db' AS o",
    "INSTALL httpfs",
    "LOAD httpfs",
    "SET enable_external_access = true",
    "SELECT 1; DROP TABLE s.t",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM read_parquet('s3://bucket/x.parquet')",
    "SELECT * FROM '/etc/passwd'",
    "SELECT * FROM 'data.csv'",
    "SELECT getenv('HOME')",
    "SELECT * FROM glob('*')",
    "SELECT * FROM query('drop table x')",
    "PRAGMA enable_profiling",
    "EXPORT DATABASE 'x'",
    "",
]


@pytest.mark.parametrize("sql", OK)
def test_allows_reads(sql):
    check(sql)


@pytest.mark.parametrize("sql", BAD)
def test_blocks_writes_and_escapes(sql):
    with pytest.raises(GuardError):
        check(sql)


def test_ensure_limit_wraps():
    out = ensure_limit("select * from s.t", 100)
    assert out.endswith("LIMIT 100")
    assert ensure_limit("select * from s.t limit 5") == "select * from s.t limit 5"
