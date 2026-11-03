# /// script
# requires-python = ">=3.11"
# dependencies = ["fastapi", "uvicorn", "langchain>=1.0", "langchain-openai>=1.0", "duckdb>=1.1", "numpy", "pandas", "python-dotenv"]
# ///
"""Offline check of the data and tools (no model calls).  Run: uv run test_app.py"""

from app import con, render_chart, run_sql, show_table

# The agent can't write or read files.
assert "SQL error" in run_sql.invoke({"sql": "DELETE FROM orders"})
assert "SQL error" in run_sql.invoke({"sql": "SELECT * FROM read_csv('/etc/passwd')"})
assert "SQL error" in run_sql.invoke({"sql": "SET enable_external_access = true"})

# Chart numbers come from SQL: any "data" the model sends is replaced.
msg = render_chart.invoke({"type": "tool_call", "id": "1", "name": "render_chart", "args": {
    "sql": "SELECT channel, SUM(revenue) AS revenue FROM orders GROUP BY 1",
    "vega_lite": {"mark": "bar", "data": {"values": [{"channel": "fake", "revenue": 1}]},
                  "encoding": {"x": {"field": "channel"}, "y": {"field": "revenue", "type": "quantitative"}}},
    "title": "Revenue by channel"}})
values = msg.artifact["spec"]["data"]["values"]
assert {v["channel"] for v in values} == {"web", "retail", "partner"}, values

msg = show_table.invoke({"type": "tool_call", "id": "2", "name": "show_table",
                         "args": {"sql": "SELECT * FROM products LIMIT 3", "title": "Products"}})
assert msg.artifact["kind"] == "table" and len(msg.artifact["rows"]) == 3

# The synthetic data holds the trends the agent should find.
share = lambda cat, yr: con.execute(
    "SELECT SUM(revenue) FILTER (WHERE category = ?) / SUM(revenue) FROM orders JOIN products USING (product_id) "
    "WHERE year(order_date) = ?", [cat, yr]).fetchone()[0]
assert share("Electronics", 2026) < share("Electronics", 2025)
web = lambda yr: con.execute("SELECT AVG((channel = 'web')::INT) FROM orders WHERE year(order_date) = ?", [yr]).fetchone()[0]
assert web(2026) > web(2025)
print("ok ·", con.execute("SELECT COUNT(*) FROM orders").fetchone()[0], "orders")
