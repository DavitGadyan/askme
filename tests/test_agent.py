from langchain_core.messages import AIMessage

from fakes import ScriptedChatModel, tool_call
from yoda.agent.fastpath import answer, extract_sql
from yoda.agent.runner import Runner


def test_extract_sql_variants():
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_sql("<think>hmm</think>Here: SELECT a FROM t") == "SELECT a FROM t"
    assert extract_sql("```\nwith x as (select 1) select * from x\n```").startswith("with x")


def test_fastpath_retries_on_error(demo_session):
    m = ScriptedChatModel(script=[
        "```sql\nSELECT categry, sum(total) FROM src_sales_xlsx.sales_orders GROUP BY 1\n```",
        "```sql\nSELECT category, round(sum(total),2) AS revenue FROM src_sales_xlsx.sales_orders "
        "GROUP BY 1 ORDER BY 2 DESC\n```",
        "Tents bring the most revenue.",
    ])
    events = []
    a = answer(demo_session, m, "revenue by category", on_event=lambda k, t: events.append(k))
    assert a.attempts == 2 and a.df is not None and a.df.iloc[0]["category"] == "Tents"
    assert "error" in events and a.text.startswith("Tents")
    assert "src_sales_xlsx.sales_orders" in a.tables


def test_fastpath_blocks_writes(demo_session):
    m = ScriptedChatModel(script=["```sql\nDROP TABLE src_sales_xlsx.sales_orders\n```"] * 5)
    a = answer(demo_session, m, "delete everything")
    assert a.df is None and a.error
    assert demo_session.query("select count(*) n from src_sales_xlsx.sales_orders").df.iloc[0, 0] > 0


def test_deep_agent_tool_loop(demo_session):
    m = ScriptedChatModel(script=[
        tool_call("search_schema", {"query": "stock on hand"}),
        tool_call("describe_table", {"table": "stock_levels"}, 1),
        tool_call("run_sql", {"sql": "SELECT sku, sum(on_hand) AS units FROM src_inventory_sqlite.stock_levels "
                                     "GROUP BY 1 ORDER BY 2 DESC LIMIT 3"}, 2),
        AIMessage(content="Most stocked SKU is shown above."),
    ])
    events = []
    r = Runner(demo_session, m).ask("what do we have most stock of?", lambda k, d: events.append((k, d)))
    assert r.mode == "deep" and r.tool_calls == 3
    names = [d["name"] for k, d in events if k == "tool_call"]
    assert names == ["search_schema", "describe_table", "run_sql"]
    results = [d["content"] for k, d in events if k == "tool_result"]
    assert "stock_levels" in results[0] and "on_hand" in results[1] and "3 rows" in results[2]
    assert demo_session.last_result is not None and len(demo_session.last_result.df) == 3


def test_deep_falls_back_to_fast_on_failure(demo_session):
    class Boom(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kw):
            if any("search_schema" in str(getattr(x, "content", "")) for x in messages[:1]) or kw.get("tools"):
                raise ValueError("bad tool call")
            return super()._generate(messages, stop, run_manager, **kw)

    m = ScriptedChatModel(script=[AIMessage(content="", tool_calls=[{"name": "nope", "args": {}, "id": "1",
                                                                      "type": "tool_call"}])])
    r = Runner(demo_session, m)
    r._deep = lambda q, e: (_ for _ in ()).throw(RuntimeError("malformed"))
    m.script = ["```sql\nSELECT count(*) AS n FROM src_customers_csv.customers\n```", "There are 240 customers."]
    out = r.ask("how many customers?")
    assert out.mode == "fast" and "240" in out.text


def test_tools_guard_and_hints(demo_session):
    from yoda.agent.tools import build_tools

    tools = {t.name: t for t in build_tools(demo_session)}
    assert tools["run_sql"].invoke({"sql": "DELETE FROM src_customers_csv.customers"}).startswith("ERROR (blocked)")
    out = tools["run_sql"].invoke({"sql": "SELECT custmer_id FROM src_customers_csv.customers"})
    assert out.startswith("ERROR") and "customer_id" in out
    assert "not found" in tools["describe_table"].invoke({"table": "nope"})
    chart = tools["make_chart"].invoke({"sql": "SELECT category, sum(total) t FROM src_sales_xlsx.sales_orders "
                                               "GROUP BY 1", "kind": "bar", "title": "Revenue"})
    assert chart.startswith("Chart saved") and demo_session.last_chart.exists()
    assert "Remembered" in tools["remember_fact"].invoke({"fact": "FY starts in April"})
    assert demo_session.catalog.facts() == ["FY starts in April"]


def test_parallel_tool_calls_are_thread_safe(demo_session):
    from concurrent.futures import ThreadPoolExecutor

    from yoda.agent.tools import build_tools

    tools = {t.name: t for t in build_tools(demo_session)}
    demo_session.wh.close()
    jobs = [("run_sql", {"sql": "SELECT count(*) FROM src_sales_xlsx.sales_orders"}),
            ("describe_table", {"table": "customers"}),
            ("search_schema", {"query": "stock"}),
            ("run_sql", {"sql": "SELECT sum(amount) FROM src_expenses_csv.expenses"})] * 10
    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(lambda j: tools[j[0]].invoke(j[1]), jobs))
    assert not any(o.startswith("ERROR") for o in outs), [o for o in outs if o.startswith("ERROR")][:2]


def test_unbacked_deep_answer_falls_back(demo_session):
    """If every run_sql failed, the deep answer is discarded and the fast path answers instead."""
    m = ScriptedChatModel(script=[
        tool_call("run_sql", {"sql": "SELECT nope FROM src_customers_csv.customers"}),
        AIMessage(content="There are 9999 customers."),  # hallucinated, unbacked
        "```sql\nSELECT count(*) AS n FROM src_customers_csv.customers\n```",
        "There are 240 customers.",
    ])
    events = []
    out = Runner(demo_session, m).ask("how many customers?", lambda k, d: events.append((k, d)))
    assert out.mode == "fast" and "240" in out.text and "9999" not in out.text
    assert any(k == "info" for k, _ in events)


def test_join_hints(demo_session):
    from yoda.agent.prompts import join_hints

    hints = join_hints(demo_session, [t["table_fqn"] for t in demo_session.catalog.tables()])
    assert "src_inventory_sqlite.stock_levels.warehouse_id = src_inventory_sqlite.warehouses.warehouse_id" in hints \
        or "src_inventory_sqlite.warehouses.warehouse_id = src_inventory_sqlite.stock_levels.warehouse_id" in hints
    assert any("customer_id" in h for h in hints)
