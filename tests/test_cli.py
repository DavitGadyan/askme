from typer.testing import CliRunner

from yoda.cli.app import app

runner = CliRunner()


def test_demo_tables_sql(tmp_path):
    ws = str(tmp_path)
    r = runner.invoke(app, ["-w", ws, "--no-banner", "demo"])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["-w", ws, "tables"])
    assert "sales_orders" in r.output
    r = runner.invoke(app, ["-w", ws, "sql", "select count(*) as n from src_customers_csv.customers"])
    assert r.exit_code == 0 and "240" in r.output
    r = runner.invoke(app, ["-w", ws, "sql", "drop table src_customers_csv.customers"])
    assert r.exit_code == 3
    r = runner.invoke(app, ["-w", ws, "describe", "customers"])
    assert r.exit_code == 0 and "customer_id" in r.output
    out = tmp_path / "x.csv"
    r = runner.invoke(app, ["-w", ws, "sql", "select * from src_inventory_sqlite.warehouses", "--export", str(out)])
    assert out.exists()
    r = runner.invoke(app, ["-w", ws, "memory", "add", "GM", "is", "revenue", "minus", "cost"])
    assert runner.invoke(app, ["-w", ws, "memory"]).output.count("GM is revenue minus cost") == 1


def test_sources_add_and_remove(tmp_path):
    ws = str(tmp_path / "w")
    f = tmp_path / "x.csv"
    f.write_text("a,b\n1,2\n")
    assert runner.invoke(app, ["-w", ws, "sources", "add", str(f)]).exit_code == 0
    assert runner.invoke(app, ["-w", ws, "ingest"]).exit_code == 0
    assert "x_csv" in runner.invoke(app, ["-w", ws, "sources", "list"]).output
    assert runner.invoke(app, ["-w", ws, "sources", "remove", "x_csv", "--purge"]).exit_code == 0
    assert "x_csv" not in runner.invoke(app, ["-w", ws, "sources", "list"]).output


def test_config_set_get(tmp_path):
    ws = str(tmp_path)
    assert runner.invoke(app, ["-w", ws, "config", "set", "agent.sql_retries", "5"]).exit_code == 0
    assert runner.invoke(app, ["-w", ws, "config", "get", "agent.sql_retries"]).output.strip() == "5"
    assert runner.invoke(app, ["-w", ws, "config", "set", "bogus.key", "1"]).exit_code == 1


def test_models_suggest_runs():
    r = runner.invoke(app, ["models", "suggest"])
    assert r.exit_code == 0 and "recommended" in r.output
