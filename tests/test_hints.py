from datetime import date

from yoda.agent.hints import dialect_hint
from yoda.agent.prompts import date_anchors
from yoda.store.profiler import semantic_type
from yoda.store.retrieval import column_note


def test_date_anchors_give_literal_ranges():
    text = date_anchors(date(2026, 12, 12))
    assert "last year = 2025: >= '2025-01-01' AND < '2026-01-01'" in text
    assert "last month = 2026-11: >= '2026-11-01' AND < '2026-12-01'" in text
    assert "last quarter = 2026-Q3: >= '2026-07-01' AND < '2026-10-01'" in text
    assert "quarter before last = 2026-Q2: >= '2026-04-01' AND < '2026-07-01'" in text
    jan = date_anchors(date(2026, 1, 15))  # year boundaries
    assert "last month = 2025-12: >= '2025-12-01' AND < '2026-01-01'" in jan
    assert "last quarter = 2025-Q4: >= '2025-10-01' AND < '2026-01-01'" in jan
    assert "quarter before last = 2025-Q3" in jan


def test_month_text_and_rate_columns_are_typed():
    top = [{"value": "2025-08"}, {"value": "2025-05"}, {"value": "2024-12"}]
    assert semantic_type("month", "VARCHAR", 24, 168, top) == "month"
    assert semantic_type("phone", "VARCHAR", 100, 100, [{"value": "+1 555 010 2030"}]) == "phone"
    assert semantic_type("discount", "DOUBLE", 3, 100, [], 0.0, 0.1) == "rate"
    assert semantic_type("discount", "DOUBLE", 30, 100, [], 0.0, 25.0) == "money"
    note = column_note({"column_name": "month", "semantic_type": "month", "min_value": "2024-12",
                        "max_value": "2026-11"})
    assert "compare as text" in note and "month >= '2026-01'" in note


def test_category_note_lists_all_values_when_few():
    c = {"column_name": "category", "semantic_type": "category", "distinct_count": 3,
         "top_values": [{"value": v} for v in ("Rent", "Payroll", "Marketing")]}
    assert column_note(c) == " values: 'Rent', 'Payroll', 'Marketing'"
    c["distinct_count"] = 40
    assert column_note(c).startswith(" e.g. ")


def test_dialect_hints():
    assert "INTERVAL" in dialect_hint("Catalog Error: Scalar Function with name timestampadd does not exist!")
    assert "strftime" in dialect_hint("Catalog Error: Scalar Function with name date_format does not exist!")
    assert "CTE" in dialect_hint("Binder Error: WHERE clause cannot contain aggregates!")
    assert "left(col, 4)" in dialect_hint("Binder Error: No function matches the given name and argument types "
                                          "'year(VARCHAR)'.")
    assert dialect_hint("Parser Error: something else") == ""


def test_demo_profile_shows_every_expense_category(demo_session):
    card = demo_session.index.cards["src_expenses_csv.expenses"]
    assert "'Payroll'" in card and "'Shipping'" in card and "[month]" in card
    assert "discount DOUBLE [rate]" in demo_session.index.cards["src_sales_xlsx.sales_orders"]
