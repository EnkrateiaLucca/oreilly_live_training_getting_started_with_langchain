# Dashboard Analytics Agent

A chat UI where a LangChain `create_agent` answers questions about a sales database. The agent writes SQL, runs it, and draws **charts and tables inline in the chat**.

## Run it

You need [uv](https://docs.astral.sh/uv/) and an OpenAI API key.

```bash
cp ../.env.example ../.env     # then put your OPENAI_API_KEY in ../.env
uv run app.py                  # open http://localhost:8000
```

`app.py` is a uv script. Its dependencies are in the header, so there is no install step. Pass a port to use another one: `uv run app.py 8010`.

The first run generates synthetic data into `data.duckdb` (seed 42, about 1 MB). Delete the file to generate it again.

## Try these

- Show monthly revenue by channel
- Which product category is declining?
- Top 10 customers by revenue
- Revenue by region last quarter

## The data

An online shop, Nov 2024 to Oct 2026:

| Table | Rows | Columns |
|---|---|---|
| `customers` | 2,000 | customer_id, region, segment, signup_date |
| `products` | 60 | product_id, name, category, unit_price |
| `orders` | ~20,500 | order_id, customer_id, product_id, order_date, channel, quantity, revenue |

The generator plants trends for the agent to find: revenue grows over time, Q4 peaks, web gains share from retail, Electronics declines and Beauty grows.

## How it works

```
browser ──POST /chat──▶ FastAPI ──▶ create_agent (gpt-6-luna)
   ▲                                  │ tools
   │  NDJSON stream                   ├─ run_sql       → rows for the model only
   │  {"token"} {"step"} {"artifact"} ├─ render_chart  → Vega-Lite spec for the UI
   └──────────────────────────────────└─ show_table    → rows for the UI
```

- **Tool artifacts.** `render_chart` and `show_table` use `@tool(response_format="content_and_artifact")`. The model gets a one-line summary. The UI gets the full payload through `ToolMessage.artifact`.
- **Numbers come from SQL.** The model writes a Vega-Lite spec with no `data`. `render_chart` runs the SQL and adds the rows, so the model never types a number into a chart.
- **Streaming.** `agent.stream(stream_mode=["messages", "updates"])` sends tokens, each tool call (with its SQL), and each artifact. The page draws artifacts where the tool ran in the answer.
- **The schema is in the system prompt**, built from `DESCRIBE` at startup, so the model uses real column names.
- **Memory.** `InMemorySaver` keeps each conversation by `thread_id` until the server stops.

## Safety

- The database opens `read_only=True`, so the agent cannot change data.
- `enable_external_access=False` and `lock_configuration=True` stop the SQL from reading local files or URLs (for example `read_csv('/etc/passwd')`), and the agent cannot turn them back on.
- Keys come from `.env`, which `.gitignore` excludes. No key is in this folder.

## Check it

```bash
uv run test_app.py
```

It makes no model calls. It confirms that writes and file reads fail, that chart data comes from the SQL, and that the planted trends exist. It imports `app.py`, so `OPENAI_API_KEY` must be set.

## Files

| File | What it is |
|---|---|
| `app.py` | Data generator, tools, agent and web server |
| `index.html` | Chat UI with Vega-Lite charts and sortable tables |
| `test_app.py` | Offline checks |
| `plan.html` | The design plan for this demo. Open it in a browser |

## Ideas for class exercises

- Add a `show_kpis(sql)` tool that draws a row of KPI tiles.
- Add a "pin to dashboard" grid that collects charts from the chat.
- Point it at a real database or a CSV upload.
- Swap the model with `init_chat_model("anthropic:...")`.
