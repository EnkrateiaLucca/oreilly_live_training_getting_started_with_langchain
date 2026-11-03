# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "fastapi",
#     "uvicorn",
#     "langchain>=1.0",
#     "langchain-openai>=1.0",
#     "duckdb>=1.1",
#     "numpy",
#     "pandas",
#     "python-dotenv",
# ]
# ///
"""Dashboard analytics agent: a create_agent that queries a DuckDB sales database
and draws charts and tables inline in a chat UI.

Run:  uv run app.py    then open http://localhost:8000
The first run generates synthetic sales data into data.duckdb (delete it to regenerate).
"""

import json
import sys
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

load_dotenv(override=True)

HERE = Path(__file__).parent
DB_PATH = HERE / "data.duckdb"


# ---------------------------------------------------------------------------
# Synthetic data: an online shop, Nov 2024 – Oct 2026
# ---------------------------------------------------------------------------
REGIONS = ["North America", "Europe", "APAC", "LATAM"]
CATEGORIES = ["Apparel", "Electronics", "Home", "Beauty", "Sports", "Toys"]
CHANNELS = ["web", "retail", "partner"]


def make_data(path: Path, seed: int = 42) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    start, end = pd.Timestamp("2024-11-01"), pd.Timestamp("2026-10-31")

    customers = pd.DataFrame({
        "customer_id": np.arange(1, 2001),
        "region": rng.choice(REGIONS, 2000, p=[0.4, 0.3, 0.2, 0.1]),
        "segment": rng.choice(["Consumer", "SMB", "Enterprise"], 2000, p=[0.7, 0.22, 0.08]),
        "signup_date": start - pd.to_timedelta(rng.integers(0, 900, 2000), unit="D"),
    })

    cat_of_product = np.repeat(CATEGORIES, 10)
    base_price = {"Apparel": 45, "Electronics": 220, "Home": 80, "Beauty": 30, "Sports": 65, "Toys": 35}
    products = pd.DataFrame({
        "product_id": np.arange(1, 61),
        "name": [f"{c} item {i % 10 + 1}" for i, c in enumerate(cat_of_product)],
        "category": cat_of_product,
        "unit_price": [round(base_price[c] * rng.uniform(0.6, 1.6), 2) for c in cat_of_product],
    })

    # Orders per day: upward trend, a Q4 peak, quieter weekends.
    days = pd.date_range(start, end, freq="D")
    t_day = np.linspace(0, 1, len(days))
    q4 = np.where(days.month.isin([11, 12]), 1.6, 1.0)
    weekend = np.where(days.dayofweek >= 5, 0.8, 1.0)
    per_day = rng.poisson(22 * (1 + 0.5 * t_day) * q4 * weekend)
    order_date = np.repeat(days.values, per_day)
    t = np.repeat(t_day, per_day)
    n = len(order_date)

    # Category mix drifts over time: Electronics declines, Beauty grows.
    w = np.tile([1.0, 1.0, 1.0, 0.7, 0.8, 0.6], (n, 1))
    w[:, 1] *= 1.3 - 0.9 * t
    w[:, 3] *= 0.8 + 0.8 * t
    category_idx = (w.cumsum(1) / w.sum(1, keepdims=True) < rng.random((n, 1))).sum(1)
    product_idx = category_idx * 10 + rng.integers(0, 10, n)

    # Channel mix drifts too: web gains share from retail.
    p_web = 0.45 + 0.25 * t
    u = rng.random(n)
    channel = np.where(u < p_web, "web", np.where(u < p_web + (1 - p_web) * 0.7, "retail", "partner"))

    quantity = rng.integers(1, 5, n)
    discount = rng.choice([0, 0, 0, 0.1, 0.2], n)
    price = products["unit_price"].to_numpy()[product_idx]
    orders = pd.DataFrame({
        "order_id": np.arange(1, n + 1),
        "customer_id": rng.integers(1, 2001, n),
        "product_id": product_idx + 1,
        "order_date": pd.to_datetime(order_date).date,
        "channel": channel,
        "quantity": quantity,
        "revenue": np.round(quantity * price * (1 - discount), 2),
    })
    customers["signup_date"] = customers["signup_date"].dt.date

    tables = {"customers": customers, "products": products, "orders": orders}
    with duckdb.connect(str(path)) as w_con:  # the only write connection; closed before the agent starts
        for name, df in tables.items():
            w_con.execute(f"CREATE TABLE {name} AS SELECT * FROM df")
    return {name: len(df) for name, df in tables.items()}


if not DB_PATH.exists():
    counts = make_data(DB_PATH)
    print(f"Generated {DB_PATH.name} · seed 42 · " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))

# Read-only and no file/network access: the agent can't change data or read e.g. read_csv('/etc/passwd').
con = duckdb.connect(str(DB_PATH), read_only=True,
                     config={"enable_external_access": False, "lock_configuration": True})


def jsonable(v):
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    return float(v) if isinstance(v, Decimal) else v


def query(sql: str, limit: int) -> tuple[list[str], list[list]]:
    cur = con.cursor().execute(sql)  # cursor() = per-thread connection; FastAPI runs requests in a threadpool
    cols = [c[0] for c in cur.description]
    return cols, [[jsonable(v) for v in row] for row in cur.fetchmany(limit)]


SCHEMA = "\n".join(
    f"- {t}(" + ", ".join(f"{c} {ty}" for c, ty, *_ in con.execute(f"DESCRIBE {t}").fetchall()) + ")"
    for (t,) in con.execute("SHOW TABLES").fetchall()
)
DATE_RANGE = con.execute("SELECT min(order_date), max(order_date) FROM orders").fetchone()


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@tool
def run_sql(sql: str) -> str:
    """Run one read-only DuckDB SELECT on the sales data and see up to 200 rows. The user does not see this output.

    Args:
        sql: A DuckDB SELECT statement over the tables in the system prompt.
    """
    try:
        cols, rows = query(sql, 200)
    except duckdb.Error as e:
        return f"SQL error: {e}. Fix the query and try again."
    lines = [" | ".join(cols), " | ".join("---" for _ in cols)] + [" | ".join(map(str, r)) for r in rows]
    return "\n".join(lines) + (f"\n({len(rows)} rows, truncated)" if len(rows) == 200 else "")


@tool(response_format="content_and_artifact")
def render_chart(sql: str, vega_lite: dict, title: str) -> tuple[str, dict | None]:
    """Draw a chart for the user, inline in the chat. Give a Vega-Lite v5 spec WITHOUT "data":
    the rows returned by `sql` are added for you. Encoding field names must match the SQL column names.
    Use temporal type for dates, and color for a second dimension.

    Args:
        sql: A DuckDB SELECT whose rows feed the chart (max 5000 rows).
        vega_lite: A Vega-Lite v5 spec with mark and encoding, and no data.
        title: A short chart title.
    """
    try:
        cols, rows = query(sql, 5000)
    except duckdb.Error as e:
        return f"SQL error: {e}. Fix the query and try again.", None
    # The model never supplies numbers: any "data" it sent is overwritten with the SQL result.
    spec = {**vega_lite, "width": "container", "data": {"values": [dict(zip(cols, r)) for r in rows]}}
    spec.pop("title", None)  # the UI card shows the title
    return f"Rendered chart '{title}' with {len(rows)} rows, columns {cols}.", {"kind": "chart", "title": title, "sql": sql, "spec": spec}


@tool(response_format="content_and_artifact")
def show_table(sql: str, title: str) -> tuple[str, dict | None]:
    """Show the user a sortable table, inline in the chat, with the rows of `sql` (max 500).

    Args:
        sql: A DuckDB SELECT whose rows to show.
        title: A short table title.
    """
    try:
        cols, rows = query(sql, 500)
    except duckdb.Error as e:
        return f"SQL error: {e}. Fix the query and try again.", None
    return f"Showed table '{title}' with {len(rows)} rows.", {"kind": "table", "title": title, "sql": sql, "columns": cols, "rows": rows}


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
agent = create_agent(
    model=init_chat_model("openai:gpt-6-luna", use_responses_api=True),
    tools=[run_sql, render_chart, show_table],
    system_prompt=(
        "You are a data analyst for an online shop. Answer only from the data, using DuckDB SQL.\n"
        f"Tables:\n{SCHEMA}\n"
        "orders.customer_id -> customers.customer_id, orders.product_id -> products.product_id. "
        f"Orders run from {DATE_RANGE[0]} to {DATE_RANGE[1]}; treat {DATE_RANGE[1]} as today.\n"
        "Use run_sql to explore. When a trend, comparison or breakdown is easier to see, call render_chart; "
        "when the user wants rows or a ranked list, call show_table. Never type numbers into a chart spec. "
        "Charts and tables appear in the chat above your text. After them, give a short markdown takeaway "
        "with the key numbers and trends; don't repeat the whole table."
    ),
    checkpointer=InMemorySaver(),
)


# ---------------------------------------------------------------------------
# Web app
# ---------------------------------------------------------------------------
app = FastAPI()


class ChatRequest(BaseModel):
    message: str
    thread_id: str


@app.post("/chat")
def chat(req: ChatRequest):
    def events():
        try:
            for mode, data in agent.stream(
                {"messages": [{"role": "user", "content": req.message}]},
                {"configurable": {"thread_id": req.thread_id}},
                stream_mode=["messages", "updates"],
            ):
                if mode == "messages":  # token-by-token output of the model
                    chunk, meta = data
                    if meta.get("langgraph_node") == "model" and chunk.text:
                        yield json.dumps({"token": chunk.text}) + "\n"
                elif data.get("model"):  # a finished model step: did it call a tool?
                    for call in data["model"]["messages"][-1].tool_calls:
                        yield json.dumps({"step": {"tool": call["name"], "sql": call["args"].get("sql", "")}}) + "\n"
                elif data.get("tools"):  # a finished tool step: did it make an artifact?
                    for msg in data["tools"]["messages"]:
                        if msg.artifact:
                            yield json.dumps({"artifact": msg.artifact}, default=str) + "\n"
        except Exception as e:
            yield json.dumps({"token": f"\n\n⚠️ {e}"}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.get("/")
def home():
    return HTMLResponse((HERE / "index.html").read_text())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, port=int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
