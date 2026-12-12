import json

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from fakes import ScriptedChatModel
from yoda.agent.runner import Runner
from yoda.learn import dataset, train
from yoda.learn.behavior import follow_ups, preferences, starter_questions, suggestions
from yoda.learn.examples import ExampleBank, feedback_cases, similarity
from yoda.learn.store import FeedbackStore
from yoda.web.server import create_app

GOOD = "SELECT round(sum(amount), 2) AS marketing FROM src_expenses_csv.expenses WHERE category = 'Marketing'"
BAD = "SELECT sum(amount) FROM src_expenses_csv.expenses"


def fast_model(sql_for=None):
    """A fake model for the fast path: echoes SQL from a verified example if one is in the prompt."""
    def responder(messages):
        text = messages[-1].content
        if "Result (" in text:
            return AIMessage(content="Here is the answer: " + text.split("Result (")[1][:200])
        if "Verified examples" in text:
            sql = text.split("```sql")[1].split("```")[0].strip()
            return AIMessage(content=f"```sql\n{sql}\n```")
        return AIMessage(content=f"```sql\n{sql_for or BAD}\n```")
    return ScriptedChatModel(responder=responder, calls=[])


def test_store_feedback_builds_example_bank_and_pairs(tmp_path):
    st = FeedbackStore(tmp_path / "f.sqlite")
    a = st.log_interaction("marketing spend?", "x", BAD, ["src_expenses_csv.expenses"], "fast", "m", 1.0)
    st.add_feedback(a, 1)
    assert [e["sql"] for e in st.examples("verified")] == [BAD]
    st.add_feedback(a, -1, reason="wrong filter")              # a changed mind replaces the example
    assert st.examples("verified") == [] and [e["sql"] for e in st.examples("avoid")] == [BAD]
    st.add_feedback(a, -1, corrected_sql=GOOD)
    assert [e["sql"] for e in st.examples("verified")] == [GOOD]
    assert st.pairs()[0]["chosen"] == GOOD and st.pairs()[0]["rejected"] == BAD
    s = st.stats()
    assert s["down"] == 1 and s["corrections"] == 1 and s["examples"] == 1 and s["preference_pairs"] == 1
    assert st.interaction(a)["reason"] == "wrong filter"


def test_similarity_and_retrieval(tmp_path):
    assert similarity("How much did we spend on marketing?", "marketing spend last year") > 0.4
    assert similarity("How many customers per region?", "marketing spend last year") < 0.2
    st = FeedbackStore(tmp_path / "f.sqlite")
    st.add_example("How much did we spend on marketing?", GOOD, ["src_expenses_csv.expenses"])
    st.add_example("Customers per region", "SELECT 1", ["gone.table"])
    bank = ExampleBank(st, {"src_expenses_csv.expenses"})
    block, hits = bank.prompt_block("How much did we spend on marketing last year?")
    assert len(hits) == 1 and GOOD in block and "Verified examples" in block
    assert bank.find("customers per region") == []          # its table no longer exists
    assert bank.find("What did the marketing team cost in payroll?") == []      # only loosely related: not used
    assert bank.prompt_block("How many warehouses are there?") == ("", [])


def test_correction_changes_the_next_answer(demo_session):
    """The learning loop end to end: wrong answer → user fixes the SQL → a similar question is answered right."""
    runner = Runner(demo_session, fast_model(), "fast")
    first = runner.ask("How much have we spent on marketing in total?")
    assert first.interaction_id and first.final_sql == BAD and first.examples_used == 0
    store = demo_session.feedback
    fixed = demo_session.query(GOOD)
    store.add_feedback(first.interaction_id, -1, reason="wrong filter", corrected_sql=fixed.sql,
                       corrected_tables=demo_session.tables_in(fixed.sql))
    events = []
    runner.new_thread()
    second = runner.ask("How much have we spent on marketing so far?", lambda k, d: events.append((k, d)))
    assert second.examples_used == 1 and "category = 'Marketing'" in second.final_sql
    assert any("verified example" in d.get("text", "") for k, d in events if k == "info")
    assert store.examples("verified")[0]["uses"] == 1
    cases = feedback_cases(demo_session)
    assert len(cases) == 1 and cases[0].sql == fixed.sql
    off = Runner(demo_session, fast_model(), "fast")
    off.use_examples = False
    assert off.ask("How much have we spent on marketing so far?").final_sql == BAD


def test_eval_runs_do_not_pollute_history(demo_session):
    from yoda.evals import runner as ev

    cases = ev.select_cases(ev.load_cases("demo"), ids=["cust-total"])
    ev.run_suite(demo_session, fast_model("SELECT count(*) FROM src_customers_csv.customers"), cases, mode="fast")
    assert demo_session.feedback.history() == []


def test_auto_mode_tries_fast_then_deep(demo_session):
    ok = Runner(demo_session, fast_model("SELECT count(*) AS n FROM src_customers_csv.customers"), "auto")
    assert ok.ask("How many customers?").mode == "fast"

    def responder(messages):
        text = str(messages[-1].content)
        if "translate business questions" in text or "failed in DuckDB" in text:
            return AIMessage(content="```sql\nSELECT nope FROM nowhere\n```")
        return AIMessage(content="I could not find that in the data.")

    events = []
    res = Runner(demo_session, ScriptedChatModel(responder=responder, calls=[]), "auto").ask(
        "How many unicorns?", lambda k, d: events.append(d.get("text", "")))
    assert res.mode == "deep" and any("deep agent" in e for e in events)


def test_follow_up_gets_previous_sql(demo_session):
    model = fast_model("SELECT region, count(*) AS n FROM src_customers_csv.customers GROUP BY 1")
    runner = Runner(demo_session, model, "fast")
    runner.ask("Customers per region?")
    runner.ask("Only the top 2")
    prompt = [c[-1].content for c in model.calls if "translate business questions" in c[-1].content][-1]
    assert "Previous question: Customers per region?" in prompt and "GROUP BY 1" in prompt
    # a 👎 on the previous answer keeps its SQL out of the next prompt
    demo_session.feedback.add_feedback(demo_session.feedback.last_interaction()["id"], -1)
    runner.ask("And the bottom 2?")
    assert "Previous question" not in [c[-1].content for c in model.calls
                                       if "translate business questions" in c[-1].content][-1]
    runner.new_thread()
    runner.ask("How many orders?")
    assert "Previous question" not in model.calls[-2][-1].content


def test_usage_boost_and_behaviour(demo_session):
    st = demo_session.feedback
    for _ in range(3):
        i = st.log_interaction("stock?", "a", "SELECT 1", ["src_inventory_sqlite.stock_levels"], "fast", "m", 1)
        st.add_feedback(i, 1)
    st.log_event("rephrase", i)
    usage = st.table_usage()
    assert usage["src_inventory_sqlite.stock_levels"] > 5
    demo_session.invalidate()
    assert demo_session.index.usage == usage
    # relevance still wins: a revenue question does not get pulled to the stock table
    assert demo_session.index.search("revenue by channel", k=1) == ["src_sales_xlsx.sales_orders"]
    sugg = suggestions(demo_session, st)
    assert sugg[0] == {"text": "stock?", "kind": "frequent"} and any(s["kind"] == "starter" for s in sugg)
    assert starter_questions(demo_session)
    assert follow_ups(demo_session, ["src_sales_xlsx.sales_orders"],
                      "SELECT sum(total) FROM src_sales_xlsx.sales_orders")
    assert preferences(st)["auto_chart"] is False
    for _ in range(4):
        st.log_event("answer_shown", i)
        st.log_event("chart_open", i, kind="line")
    p = preferences(st)
    assert p["auto_chart"] and p["chart_kind"] == "line" and p["learned"]
    st.reset_personalisation()
    assert preferences(st)["auto_chart"] is False and st.stats()["examples"] == 1


def test_dataset_export_and_eval_collect(demo_session, tmp_path):
    from yoda.evals.runner import CaseResult, EvalRun

    st = demo_session.feedback
    i = st.log_interaction("marketing spend?", "x", BAD, ["src_expenses_csv.expenses"], "fast", "m", 1.0)
    st.add_feedback(i, -1, corrected_sql=GOOD)
    run = EvalRun("demo", "fast", "m", "now", [
        CaseResult("a", "q dev failed", [], "dev", pred_sql="SELECT 2", gold_sql="SELECT 1"),
        CaseResult("b", "q test", [], "test", pred_sql="SELECT 2", gold_sql="SELECT 1")])
    assert dataset.collect_from_eval(demo_session, run, teach=True) == 1     # test split is never used
    r = dataset.export(demo_session, tmp_path / "ds")
    assert r["sft"] == 2 and r["dpo"] == 2
    row = json.loads((tmp_path / "ds" / "dpo.jsonl").read_text().splitlines()[0])
    assert row["chosen"] == f"```sql\n{GOOD}\n```" and BAD in row["rejected"]
    prompt = row["prompt"][0]["content"]
    assert "src_expenses_csv.expenses" in prompt and "PERIODS" in prompt and "Verified examples" not in prompt
    assert "Oak Street" not in json.dumps(row["chosen"])  # SQL and schema only
    assert any(e["source"] == "eval-correction" for e in st.examples("verified"))


def test_train_planning_without_gpu_packages(demo_session, tmp_path, monkeypatch):
    from yoda.models.catalog import get_model

    assert train.base_repo(get_model("qwen2.5-7b")) == "Qwen/Qwen2.5-7B-Instruct"
    st = demo_session.feedback
    for n in range(6):
        st.add_example(f"question number {n} about marketing", GOOD, ["src_expenses_csv.expenses"], source="correction")
    data = train.prepare(demo_session, tmp_path / "work")
    held = [c for c in data["gate"] if c["id"].startswith("example-")]
    assert len(held) == 1 and data["sft"] == 5                  # held-out example removed from training
    assert any(not c["id"].startswith("example-") for c in data["gate"])  # demo test split is in the gate
    cmd = train.command("Qwen/x", tmp_path / "work", tmp_path / "out", epochs=2, four_bit=True)
    assert "--four-bit" in cmd and "--gate" in cmd
    outs = [{"id": c["id"], "base": "```sql\nSELECT 1\n```", "tuned": f"```sql\n{c['sql']}\n```"} for c in data["gate"]]
    gate = train.score_gate(demo_session, data["gate"], outs)
    assert gate["passed"] and gate["tuned"] == gate["cases"] and gate["base"] == 0
    st2 = train.status(demo_session)
    assert st2["examples"] == 6 and not st2["ready"]
    try:
        train.run(demo_session, get_model("qwen2.5-0.5b"), None)
        raise AssertionError("should refuse")
    except RuntimeError as e:
        assert "not installed" in str(e)


def test_web_api(demo_session):
    from yoda.gateway.core import Gateway
    from yoda.gateway.model import guard

    model = guard(fast_model("SELECT region, count(*) AS n FROM src_customers_csv.customers GROUP BY 1"),
                  Gateway.for_session(demo_session))
    runner = Runner(demo_session, model, "fast")
    app = create_app(demo_session, runner, "fake-model", token="tok")
    c = TestClient(app)
    assert c.get("/").status_code == 401 and c.get("/api/state").status_code == 401
    assert c.get("/api/state", headers={"X-Yoda-Token": "tok", "Origin": "http://evil.example"}).status_code == 403
    page = c.get("/?t=tok")
    assert page.status_code == 200 and "<svg" in page.text and "__TOKEN__" not in page.text
    h = {"X-Yoda-Token": "tok"}
    st = c.get("/api/state", headers=h).json()
    assert st["model"] == "fake-model" and len(st["tables"]) == 6 and st["suggestions"]
    lines = [json.loads(x) for x in c.post("/api/ask", headers=h, json={"question": "customers per region?"}).text.splitlines()]
    done = lines[-1]
    assert done["type"] == "done" and done["result"]["columns"] == ["region", "n"] and len(done["result"]["rows"]) == 4
    assert done["interaction_id"] and done["result"]["numeric"] == ["n"]
    iid = done["interaction_id"]
    assert c.post("/api/feedback", headers=h, json={"interaction_id": iid, "rating": 1}).json()["example"]
    bad = c.post("/api/fix", headers=h, json={"interaction_id": iid, "sql": "DROP TABLE x"})
    assert bad.status_code == 400 and "blocked" in bad.json()["error"]
    ok = c.post("/api/fix", headers=h, json={"interaction_id": iid, "sql": "SELECT count(*) AS n FROM src_customers_csv.customers"})
    assert ok.json()["result"]["rows"] == [[240]]
    assert c.post("/api/sql", headers=h, json={"sql": "SELECT * FROM read_csv('/etc/passwd')"}).status_code == 400
    c.post("/api/event", headers=h, json={"kind": "chart_open", "interaction_id": iid, "payload": {"kind": "bar"}})
    c.post("/api/event", headers=h, json={"kind": "not-a-kind"})
    assert [e["kind"] for e in demo_session.feedback.events()][:1] == ["chart_open"]
    ins = c.get("/api/insights", headers=h).json()
    assert ins["feedback"]["corrections"] == 1 and ins["examples"] and ins["gateway"]["enabled"] is True
    assert ins["training"]["examples"] >= 1
    ex = [e for e in ins["examples"] if e["status"] == "verified"][0]
    assert c.delete(f"/api/examples/{ex['id']}", headers=h).json()["ok"]
    blocked = [json.loads(x) for x in c.post("/api/ask", headers=h, json={"question": "DROP TABLE customers"}).text.splitlines()]
    assert blocked[-1]["mode"] == "blocked"
