"""Live Postgres + MongoDB via Docker. Run with: uv run pytest -m integration"""

import shutil
import subprocess
import time
import uuid

import pytest

pytestmark = pytest.mark.integration

PG_PORT, MONGO_PORT = 55432, 57017


def _docker_ok() -> bool:
    return shutil.which("docker") is not None and subprocess.run(["docker", "info"], capture_output=True).returncode == 0


@pytest.fixture(scope="module")
def containers():
    if not _docker_ok():
        pytest.skip("docker not available")
    tag = uuid.uuid4().hex[:6]
    pg, mg = f"yoda-it-pg-{tag}", f"yoda-it-mongo-{tag}"
    subprocess.run(["docker", "run", "-d", "--rm", "--name", pg, "-e", "POSTGRES_PASSWORD=pw", "-e",
                    "POSTGRES_DB=shop", "-p", f"127.0.0.1:{PG_PORT}:5432", "postgres:16-alpine"], check=True,
                   capture_output=True)
    subprocess.run(["docker", "run", "-d", "--rm", "--name", mg, "-p", f"127.0.0.1:{MONGO_PORT}:27017", "mongo:7"],
                   check=True, capture_output=True)
    try:
        import psycopg

        for _ in range(60):
            try:
                with psycopg.connect(f"postgresql://postgres:pw@127.0.0.1:{PG_PORT}/shop") as c:
                    c.execute("CREATE TABLE IF NOT EXISTS invoices (id int primary key, customer text, "
                              "amount numeric(10,2), issued_on date, updated_at timestamp default now())")
                    c.execute("INSERT INTO invoices SELECT g, 'cust' || (g % 7), g * 10.5, date '2026-01-01' + g, "
                              "now() FROM generate_series(1, 100) g ON CONFLICT DO NOTHING")
                break
            except psycopg.OperationalError:
                time.sleep(1)
        from pymongo import MongoClient

        mc = MongoClient(f"mongodb://127.0.0.1:{MONGO_PORT}", serverSelectionTimeoutMS=30000)
        mc.crm.contacts.insert_many([{"name": f"n{i}", "company": {"name": "Acme", "size": i},
                                      "deals": [{"stage": "won", "value": i * 100}]} for i in range(20)])
        yield
    finally:
        subprocess.run(["docker", "rm", "-f", pg, mg], capture_output=True)


def test_discover_connect_ingest_query(containers, tmp_path):
    from yoda.agent.session import Session
    from yoda.discovery import scan_docker, scan_localhost
    from yoda.discovery.network import scan_hosts
    import asyncio

    found = asyncio.run(scan_hosts(["127.0.0.1"], [PG_PORT, MONGO_PORT], timeout=1, origin="localhost"))
    assert {c.location for c in found} == {f"127.0.0.1:{PG_PORT}", f"127.0.0.1:{MONGO_PORT}"}
    dock = {c.kind for c in scan_docker()}
    assert {"postgres", "mongodb"} <= dock

    from typer.testing import CliRunner

    from yoda.cli.app import app

    r = CliRunner()
    ws = str(tmp_path)
    out = r.invoke(app, ["-w", ws, "sources", "add", f"postgresql://postgres:pw@127.0.0.1:{PG_PORT}/shop"])
    assert out.exit_code == 0 and "connected" in out.output, out.output
    out = r.invoke(app, ["-w", ws, "sources", "add", f"mongodb://127.0.0.1:{MONGO_PORT}/crm"])
    assert "connected" in out.output, out.output
    out = r.invoke(app, ["-w", ws, "ingest"])
    assert out.exit_code == 0, out.output
    s = Session.open(ws)
    tables = {t["table_fqn"]: t["row_count"] for t in s.catalog.tables()}
    pg_t = next(k for k in tables if k.endswith(".invoices"))
    assert tables[pg_t] == 100
    assert any(k.endswith(".contacts") for k in tables) and any(k.endswith("contacts__deals") for k in tables)
    assert float(s.query(f"select sum(amount) from {pg_t}").df.iloc[0, 0]) == pytest.approx(sum(g * 10.5 for g in
                                                                                                range(1, 101)))
    s.wh.close()
    # refresh is a no-op when unchanged
    out = r.invoke(app, ["-w", ws, "ingest", "--refresh"])
    assert "0 table(s) loaded" in out.output
    # credentials were not written to the warehouse or audit log
    assert b"pw@" not in (tmp_path / ".yoda" / "warehouse.duckdb").read_bytes()
    assert "pw@" not in (tmp_path / ".yoda" / "audit.log").read_text()


def test_source_session_is_read_only(containers):
    from yoda.connectors.sql import SqlConnector
    import sqlalchemy as sa

    c = SqlConnector("x", secret=f"postgresql://postgres:pw@127.0.0.1:{PG_PORT}/shop", kind="postgres")
    with pytest.raises(Exception, match="read-only"):
        with c.engine.connect() as con:
            con.execute(sa.text("DELETE FROM invoices"))
    c.close()
