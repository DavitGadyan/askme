"""Deep-agent subagent definitions."""

from __future__ import annotations

from yoda.agent.prompts import SUBAGENT_REPORT_PROMPT, SUBAGENT_SQL_PROMPT
from yoda.agent.tools import ANALYST_TOOLS


def build_subagents(tools) -> list[dict]:
    analyst_tools = [t for t in tools if t.name in ANALYST_TOOLS]
    report_tools = [t for t in tools if t.name != "remember_fact"]
    return [
        {
            "name": "sql-analyst",
            "description": "Computes figures from the data warehouse with SQL. Use for one focused sub-question, "
                           "e.g. 'total revenue per month in 2025'. Returns numbers + SQL.",
            "system_prompt": SUBAGENT_SQL_PROMPT,
            "tools": analyst_tools,
        },
        {
            "name": "report-writer",
            "description": "Writes a multi-section business report with charts and saves it. Use when the user "
                           "asks for a report, summary, overview or review.",
            "system_prompt": SUBAGENT_REPORT_PROMPT,
            "tools": report_tools,
        },
    ]
