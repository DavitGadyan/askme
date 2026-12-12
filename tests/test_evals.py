import pandas as pd
from langchain_core.messages import AIMessage

from fakes import ScriptedChatModel
from yoda.evals import runner as ev
from yoda.evals.score import answer_has_figures, frames_match, numbers_in


def df(**cols):
    return pd.DataFrame(cols)


def test_frames_match_ignores_names_order_and_extra_columns():
    gold = df(region=["East", "West"], n=[64, 57])
    pred = df(cnt=[57.0, 64.0], pct=[1, 2], area=["west", "EAST"])
    assert frames_match(pred, gold)
    assert not frames_match(df(area=["East", "West"], cnt=[57, 64]), gold)  # values swapped between rows
    assert not frames_match(df(area=["East"], cnt=[64]), gold)


def test_frames_match_rounding_and_month_dates():
    gold = df(month=["2026-07", "2026-08"], revenue=[6166.55, 6623.0])
    pred = df(m=pd.to_datetime(["2026-07-01", "2026-08-01"]), r=[6166.549999, 6623.004])
    assert frames_match(pred, gold)
    assert frames_match(pred, gold, ordered=True)
    assert not frames_match(pred.iloc[::-1].reset_index(drop=True), gold, ordered=True)


def test_answer_figures():
    gold = df(product=["Winter Bag 0F"], revenue=[15734.1])
    ok, missing = answer_has_figures("The top product was Winter Bag 0F with $15,734.10.", gold)
    assert ok and not missing
    ok, missing = answer_has_figures("About $15.7K for the winter bag 0f", gold)
    assert not ok and missing == ["15734.1"]
    assert numbers_in("we sold 1,204 units for $3.5") == [1204.0, 3.5]
    assert answer_has_figures("growth was 12.3%", df(g=[12.34]), tol=0.15)[0]


def test_load_and_select_cases():
    cases = ev.load_cases("demo")
    assert len(cases) >= 40 and len({c.id for c in cases}) == len(cases)
    assert {c.split for c in cases} == {"dev", "test"}
    assert all(c.split == "test" for c in ev.select_cases(cases, split="test"))
    assert len(ev.select_cases(cases, tags=["join"], limit=3)) == 3
    assert sum(bool(c.setup) for c in cases) == 3


def test_gold_sql_runs_on_demo_data(demo_session):
    for c in ev.load_cases("demo"):
        res = demo_session.query(c.sql)
        assert res.total_rows > 0, c.id


def test_run_suite_scores_right_and_wrong(demo_session, tmp_path):
    cases = ev.select_cases(ev.load_cases("demo"), ids=["cust-total", "orders-count"])

    def responder(messages):
        text = messages[-1].content
        if "Result (" in text:  # answer step: quote the result
            return AIMessage(content="We have 240 customers." if "customers" in text else "There are 1 orders.")
        if "customers" in text.split("Question:")[-1]:
            return AIMessage(content="```sql\nSELECT count(*) FROM src_customers_csv.customers\n```")
        return AIMessage(content="```sql\nSELECT 1 AS orders\n```")

    run = ev.run_suite(demo_session, ScriptedChatModel(responder=responder), cases, mode="fast", model_label="fake")
    by = {r.id: r for r in run.results}
    assert by["cust-total"].passed and by["cust-total"].sql_ok and by["cust-total"].answer_ok
    assert not by["orders-count"].passed and not by["orders-count"].sql_ok
    assert run.summary()["passed"] == 1 and run.summary()["cases"] == 2
    path = ev.save_run(run, tmp_path / "evals")
    assert ev.load_run(path)["summary"]["accuracy"] == 0.5
    assert ev.find_run(tmp_path / "evals", "last") == path


def test_rounding_is_half_up_and_zero_answers():
    gold = df(channel=["Online", "Store"], share=[38.3, 52.3])
    pred = df(channel=["Store", "Online"], rev=[392413.7, 287172.7], share=[52.272381, 38.253509])
    assert frames_match(pred, gold)
    assert answer_has_figures("No customers have never placed an order.", df(n=[0]))[0]
    assert not answer_has_figures("12 customers never ordered.", df(n=[0]))[0]
