# AI Data Analyst Agent (Python)

A modular, tool-calling **AI Data Analyst Agent** built in Python with **Gemini (`google-genai`)**, **pandas**, **matplotlib**, and **Streamlit**. Upload or point to any CSV, TSV, Excel, or JSON dataset and ask questions in plain English—the agent inspects the data, runs validated pandas queries, checks data quality, generates charts, and writes Markdown insight reports.

It also includes an **Offline Demo Mode** that routes common analytics requests to the real pandas/matplotlib tools so you can test the entire project immediately without an API key.

## Project Structure

```text
ai-data-analyst-agent/
├── app.py                  # Streamlit web UI
├── main.py                 # Interactive & single-shot CLI
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── data/
│   └── sample_sales.csv    # 240-row sample sales dataset (with realistic quality quirks)
├── outputs/
│   ├── charts/             # Generated PNG charts
│   └── reports/            # Generated Markdown reports
├── src/
│   ├── __init__.py
│   ├── config.py           # Settings and lightweight .env loader
│   ├── data_loader.py      # CSV/TSV/Excel/JSON loader with auto date parsing
│   ├── sandbox.py          # AST-validated pandas execution sandbox
│   ├── tools.py            # AnalystToolkit (stats, quality audit, charts, reports)
│   ├── offline_analyst.py  # Deterministic no-API-key fallback planner
│   └── agent.py            # Multi-step Gemini function-calling agent loop
└── tests/
    └── test_analyst.py     # Unit & mocked tool-loop tests
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure your Gemini API key (optional for Offline Demo)
**Local:** Copy `.env.example` to `.env` and set your key:
```bash
GEMINI_API_KEY=your_actual_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```
**Streamlit Community Cloud:** Do **not** commit real keys to GitHub. In **App Settings → Secrets**, paste (see `.streamlit/secrets.toml.example`):
```toml
GEMINI_API_KEY = "your_actual_key_here"
GEMINI_MODEL = "gemini-3.5-flash-lite"
```
If `GEMINI_API_KEY` is not set, the app automatically falls back to **Offline Demo Mode**. Server-configured keys stay on the backend and are not pre-filled into the browser input field.

### 3. Run the CLI

Interactive chat with the sample dataset:
```bash
python main.py
```

Single-shot question on any file:
```bash
python main.py --file data/sample_sales.csv --question "Give me a full EDA report"
```

Force offline mode:
```bash
python main.py --offline --question "Check data quality and outliers"
```

CLI commands inside interactive mode: `/schema`, `/reset`, `/help`, `/exit`.

### 4. Run the Streamlit Web UI
```bash
streamlit run app.py
```

## Built-in Agent Tools

| Tool | Purpose |
| --- | --- |
| `get_dataset_overview` | Shape, column types, missing counts, memory usage, and sample rows |
| `get_summary_statistics` | Numeric, categorical, and datetime descriptive stats |
| `check_data_quality` | Quality score, missing %, duplicates, constant columns, and IQR outliers |
| `detect_anomalies` | Pinpoints exact anomalous rows via IQR or Z-score thresholding |
| `forecast_metric` | Linear trend forecast with R² score and optional forecast chart |
| `run_pandas_query` | Restricted AST-validated pandas/numpy snippet execution on a copy of `df` |
| `create_chart` | Generates PNG charts (`bar`, `line`, `scatter`, `hist`, `box`, `heatmap`, `pie`) |
| `save_insight_report` | Saves structured Markdown executive reports to `outputs/reports/` |

## Running Tests
```bash
python -m unittest discover -s tests -v
```

## Security Note
`src/sandbox.py` validates Python ASTs to block imports, file I/O, `eval`/`exec`, and dunder attribute access during local analysis. It is designed for local interactive safety and should not be exposed directly as a sandbox for untrusted multi-tenant code execution without OS/container isolation.
