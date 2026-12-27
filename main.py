"""Command-line interface for the AI Data Analyst Agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.agent import DataAnalystAgent
from src.config import get_settings
from src.data_loader import load_dataset
from src.tools import AnalystToolkit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Data Analyst Agent (CLI)")
    parser.add_argument(
        "--file",
        "-f",
        type=str,
        default=None,
        help="Path to CSV, TSV, Excel (.xlsx/.xls), or JSON dataset (defaults to sample_sales.csv).",
    )
    parser.add_argument(
        "--question",
        "-q",
        type=str,
        default=None,
        help="Run a single question non-interactively and exit.",
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default=None,
        help="Override Gemini model name (default from GEMINI_MODEL or gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force deterministic offline mode (no API key required).",
    )
    return parser.parse_args()


def print_response(resp) -> None:
    print("\n" + "=" * 72)
    print(resp.answer)
    if resp.charts:
        print("\nCharts saved:")
        for path in resp.charts:
            print(f"  - {path}")
    if resp.reports:
        print("\nReports saved:")
        for path in resp.reports:
            print(f"  - {path}")
    if resp.tool_trace:
        tools_used = ", ".join(t["tool"] for t in resp.tool_trace)
        print(f"\n[Tools executed: {tools_used}]")
    print("=" * 72 + "\n")


def main() -> int:
    args = parse_args()
    settings = get_settings()

    dataset_path = Path(args.file) if args.file else settings.sample_data_path
    try:
        df = load_dataset(dataset_path)
    except Exception as exc:
        print(f"Error loading dataset '{dataset_path}': {exc}", file=sys.stderr)
        return 1

    toolkit = AnalystToolkit(
        df=df,
        dataset_name=dataset_path.name,
        charts_dir=settings.charts_dir,
        reports_dir=settings.reports_dir,
        max_result_chars=settings.max_result_chars,
    )

    def log_tool(name: str, tool_args: dict) -> None:
        preview = str(tool_args)
        if len(preview) > 100:
            preview = preview[:97] + "..."
        print(f"  -> calling {name}({preview})")

    agent = DataAnalystAgent(
        toolkit=toolkit,
        settings=settings,
        model=args.model,
        offline=args.offline,
        on_tool_call=log_tool,
    )

    print(f"Loaded dataset: {dataset_path.name} ({df.shape[0]} rows x {df.shape[1]} cols)")
    print(f"Agent mode: {agent.mode_label}")

    if args.question:
        resp = agent.ask(args.question)
        print_response(resp)
        return 0

    print("\nInteractive mode — type a question, or /suggest, /brief, /schema, /reset, /help, /exit.\n")
    while True:
        try:
            user_input = input("Ask > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return 0

        if not user_input:
            continue
        cmd = user_input.lower()
        if cmd in {"/exit", "/quit", "exit", "quit"}:
            print("Goodbye!")
            return 0
        if cmd == "/help":
            print(
                "\nCommands:\n"
                "  /suggest - Show smart questions tailored to this dataset\n"
                "  /brief   - Generate an AI Executive Data Brief\n"
                "  /schema  - Show dataset columns and types\n"
                "  /reset   - Clear conversation memory\n"
                "  /exit    - Quit\n\n"
                "Example questions:\n"
                "  - Give me a full EDA report with charts\n"
                "  - Forecast monthly revenue for the next 3 months\n"
                "  - Detect the top anomalies in profit\n"
                "  - Check data quality, missing values, and outliers\n"
            )
            continue
        if cmd == "/suggest":
            print("\nSuggested questions:")
            for i, q in enumerate(toolkit.suggest_questions(), 1):
                print(f"  {i}. {q}")
            print()
            continue
        if cmd == "/brief":
            resp = agent.generate_executive_brief()
            print_response(resp)
            continue
        if cmd == "/schema":
            print("\n" + toolkit.get_schema_summary() + "\n")
            continue
        if cmd == "/reset":
            agent.reset_history()
            print("Conversation history cleared.\n")
            continue

        try:
            resp = agent.ask(user_input)
            print_response(resp)
        except Exception as exc:
            print(f"\nError during analysis: {exc}\n", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
