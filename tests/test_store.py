import json

import pandas as pd

from yoda.connectors.files import ExcelConnector, detect_header, tidy_sheet
from yoda.connectors.mongodb import flatten_docs
from yoda.store.warehouse import normalize_frame


def test_demo_ingestion_catalog(demo_session):
    s = demo_session
    names = {t["table_fqn"] for t in s.catalog.tables()}
    assert {"src_sales_xlsx.sales_orders", "src_sales_xlsx.sales_products", "src_customers_csv.customers",
            "src_inventory_sqlite.stock_levels", "src_inventory_sqlite.warehouses",
            "src_expenses_csv.expenses"} <= names
    cols = {c["column_name"]: c for c in s.catalog.columns("src_sales_xlsx.sales_orders")}
    assert cols["total"]["semantic_type"] == "money"
    assert cols["order_date"]["semantic_type"] == "date"
    assert cols["category"]["semantic_type"] == "category"
    assert cols["order_id"]["original_name"] == "Order ID"
    assert cols["updated_at"]["semantic_type"] == "date" if "updated_at" in cols else True
    stock = {c["column_name"]: c for c in s.catalog.columns("src_inventory_sqlite.stock_levels")}
    assert stock["updated_at"]["semantic_type"] == "date"


def test_excel_title_row_header_detection(demo_session):
    s = demo_session
    df = s.query("select * from src_sales_xlsx.sales_orders limit 1").df
    assert "order_id" in df.columns and "total" in df.columns  # title row above header skipped


def test_query_totals_match_source(demo_session, tmp_path):
    s = demo_session
    src = pd.read_excel(s.ws.root / "demo" / "sales.xlsx", sheet_name="Orders", skiprows=2)
    got = s.query("select round(sum(total), 2) t from src_sales_xlsx.sales_orders").df.iloc[0, 0]
    assert abs(got - round(src["Total"].sum(), 2)) < 0.05


def test_refresh_skips_unchanged(demo_session):
    from yoda.store.sync import ingest_source

    s = demo_session
    src = s.catalog.get("customers_csv")
    res = ingest_source(s.wh, s.catalog, src, refresh=True)
    assert res.tables == [] and res.skipped
    p = s.ws.root / "demo" / "customers.csv"
    p.write_text(p.read_text() + "C9999,New Person,n@example.com,North,Retail,2026-01-01\n")
    import os, time

    os.utime(p, (time.time() + 5, time.time() + 5))
    res = ingest_source(s.wh, s.catalog, s.catalog.get("customers_csv"), refresh=True)
    assert res.tables and res.tables[0][1] == 241


def test_retrieval_ranks_relevant_tables(demo_session):
    idx = demo_session.index
    assert idx.search("revenue by product category", k=2)[0] == "src_sales_xlsx.sales_orders"
    assert idx.search("stock on hand per warehouse", k=1)[0] == "src_inventory_sqlite.stock_levels"
    assert idx.search("marketing expenses per month", k=1)[0] == "src_expenses_csv.expenses"


def test_readonly_connection_blocks_writes(demo_session):
    import duckdb
    import pytest

    con = demo_session.wh.ro()
    with pytest.raises(duckdb.Error):
        con.execute("CREATE TABLE x AS SELECT 1")
    with pytest.raises(duckdb.Error):
        con.execute("SELECT * FROM read_csv_auto('/etc/hostname')")


def test_header_detection():
    raw = pd.DataFrame([["Report title", None, None], [None, None, None], ["Name", "Qty", "Price"],
                        ["a", 1, 2.0], ["b", 3, 4.0], ["Total", 4, 6.0]])
    assert detect_header(raw.dropna(how="all").reset_index(drop=True)) == 1
    df = tidy_sheet(raw)
    assert list(df.columns) == ["Name", "Qty", "Price"] and len(df) == 2


def test_normalize_frame_names_and_mixed_types():
    df = pd.DataFrame({"Order ID": [1, 2], "Order ID ": [3, 4], "Unnamed: 2": ["x", 5], "Total $": [1.0, None]})
    out, cmap = normalize_frame(df)
    assert list(out.columns) == ["order_id", "order_id_2", "col", "total"]
    assert out["col"].tolist() == ["x", "5"]
    assert cmap["order_id"] == "Order ID"


def test_mongo_flatten_with_child_tables():
    docs = [{"_id": 1, "customer": {"name": "Ana", "addr": {"city": "Yerevan"}}, "tags": ["a", "b"],
             "items": [{"sku": "X", "qty": 2}, {"sku": "Y", "qty": 1}]},
            {"_id": 2, "customer": {"name": "Ben"}, "items": []}]
    main, children = flatten_docs(docs)
    assert set(main.columns) >= {"_id", "customer__name", "customer__addr__city", "tags"}
    assert json.loads(main.loc[0, "tags"]) == ["a", "b"]
    items = children["items"]
    assert len(items) == 2 and set(items["_parent_id"]) == {1} and set(items["sku"]) == {"X", "Y"}


def test_mongo_connector_with_mongomock(tmp_path):
    import mongomock

    from yoda.agent.session import Session
    from yoda.connectors.mongodb import MongoConnector
    from yoda.discovery.models import Candidate
    from yoda.store import sync

    client = mongomock.MongoClient()
    client.shop.orders.insert_many([{"n": i, "lines": [{"sku": "A", "q": i}]} for i in range(5)])
    s = Session.open(tmp_path)
    src, _ = s.catalog.upsert_candidate(Candidate(kind="mongodb", location="127.0.0.1:27017", origin="manual",
                                                  options={"database": "shop"}))
    s.catalog.update_source(src.id, status="connected")
    orig = sync.connector_for
    sync.connector_for = lambda _src: MongoConnector("x", {"database": "shop"}, client=client)
    try:
        res = sync.ingest_source(s.wh, s.catalog, s.catalog.get(src.id))
    finally:
        sync.connector_for = orig
    tables = dict(res.tables)
    assert tables[f"{src.schema}.orders"] == 5
    assert tables[f"{src.schema}.orders__lines"] == 5
