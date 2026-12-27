"""Deterministic offline analyst fallback (no API key required).

Routes common analytics questions directly to the real pandas/matplotlib
tools in AnalystToolkit so users can run and explore the project immediately.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .tools import AnalystToolkit


def _pick_metric_and_dim(df: pd.DataFrame) -> tuple[str | None, str | None, str | None]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    dt_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    cat_cols = [
        c
        for c in df.columns
        if c not in numeric_cols
        and c not in dt_cols
        and 2 <= df[c].nunique(dropna=True) <= 20
    ]

    metric = next(
        (c for c in numeric_cols if any(k in c.lower() for k in ("revenue", "sales", "amount", "profit", "total"))),
        numeric_cols[0] if numeric_cols else None,
    )
    dim = next(
        (c for c in cat_cols if any(k in c.lower() for k in ("region", "category", "segment", "channel", "product"))),
        cat_cols[0] if cat_cols else None,
    )
    date_col = dt_cols[0] if dt_cols else None
    return metric, dim, date_col


def run_offline_analysis(
    toolkit: AnalystToolkit,
    question: str,
) -> tuple[str, list[dict]]:
    """Run heuristic tool calls matching the user's question."""
    q = question.lower()
    df = toolkit.df
    metric, dim, date_col = _pick_metric_and_dim(df)
    trace: list[dict] = []

    def call(name: str, args: dict) -> dict:
        out = toolkit.dispatch(name, args)
        trace.append({"tool": name, "args": args, "ok": out.get("ok", False)})
        return out

    # Explicit full report / EDA
    if any(k in q for k in ("report", "full", "eda", "comprehensive", "everything", "executive")):
        overview = call("get_dataset_overview", {"sample_rows": 5})
        stats = call("get_summary_statistics", {})
        quality = call("check_data_quality", {})

        sections = [
            "## Executive Overview",
            f"- **Rows / Columns:** {overview['rows']} rows × {overview['columns_count']} columns",
            f"- **Data Quality Score:** {quality['quality_score']}/100",
            f"- **Duplicate Rows:** {quality['duplicate_rows']}",
            f"- **Missing-Value Columns:** {', '.join(quality['missing_values'].keys()) or 'None'}",
            f"- **Outlier Columns (IQR):** {', '.join(quality['iqr_outliers'].keys()) or 'None'}",
        ]

        if metric and metric in stats["numeric"]:
            ms = stats["numeric"][metric]
            sections.extend([
                f"\n## Primary Metric: `{metric}`",
                f"- **Total:** {ms['sum']:,.2f}",
                f"- **Average:** {ms['mean']:,.2f} (median: {ms['median']:,.2f})",
                f"- **Range:** {ms['min']:,.2f} to {ms['max']:,.2f}",
            ])

        chart_refs = []
        if metric and dim:
            c1 = call(
                "create_chart",
                {
                    "chart_type": "bar",
                    "x": dim,
                    "y": metric,
                    "agg": "sum",
                    "title": f"Total {metric.title()} by {dim.title()}",
                    "filename": f"report_{metric}_by_{dim}.png",
                },
            )
            if c1.get("ok"):
                chart_refs.append(c1["filename"])
        if metric and date_col:
            c2 = call(
                "create_chart",
                {
                    "chart_type": "line",
                    "x": date_col,
                    "y": metric,
                    "agg": "sum",
                    "title": f"Monthly {metric.title()} Trend",
                    "filename": f"report_{metric}_trend.png",
                },
            )
            if c2.get("ok"):
                chart_refs.append(c2["filename"])
        if len(df.select_dtypes(include=[np.number]).columns) >= 2:
            c3 = call(
                "create_chart",
                {
                    "chart_type": "heatmap",
                    "title": "Numeric Feature Correlation Heatmap",
                    "filename": "report_correlation_heatmap.png",
                },
            )
            if c3.get("ok"):
                chart_refs.append(c3["filename"])

        if chart_refs:
            sections.append("\n## Generated Visuals")
            for name in chart_refs:
                sections.append(f"- `{name}` (`../charts/{name}`)")

        body = "\n".join(sections)
        report = call(
            "save_insight_report",
            {
                "title": f"Automated EDA Report — {toolkit.dataset_name}",
                "markdown_content": body,
                "filename": "automated_eda_report.md",
            },
        )
        answer = (
            body
            + (f"\n\nSaved report to `{report['report_path']}`." if report.get("ok") else "")
            + "\n\n_(Running in offline mode — set `GEMINI_API_KEY` for open-ended natural language reasoning.)_"
        )
        return answer, trace

    # Forecast / projection
    if any(k in q for k in ("forecast", "predict", "project", "future", "next")) and date_col and metric:
        chosen_metric = next((c for c in df.select_dtypes(include=[np.number]).columns if c.lower() in q), metric)
        fc = call(
            "forecast_metric",
            {
                "date_column": date_col,
                "metric_column": chosen_metric,
                "periods": 3,
                "freq": "M",
                "create_plot": True,
                "filename": f"forecast_{chosen_metric}.png",
            },
        )
        if fc.get("ok"):
            rows = "\n".join(f"- **{item['period']}:** {item['forecast']:,.2f}" for item in fc["forecast"])
            answer = (
                f"### Linear Trend Forecast for `{chosen_metric}`\n"
                f"- **Trend direction:** {fc['trend_direction']} ({fc['slope_per_period']:+,.2f} per month)\n"
                f"- **R² fit:** {fc['r_squared']:.2f}\n\n"
                f"**Projected Next 3 Months:**\n{rows}\n\n"
                f"_{fc['note']}_\n\n_(Offline mode)_"
            )
            return answer, trace

    # Anomaly detection (row-level)
    if any(k in q for k in ("anomal", "unusual", "spike", "weird", "extreme")):
        chosen_metric = next((c for c in df.select_dtypes(include=[np.number]).columns if c.lower() in q), metric)
        if chosen_metric:
            an = call("detect_anomalies", {"column": chosen_metric, "method": "iqr", "top_n": 8})
            if an.get("ok"):
                lines = [
                    f"### Top Anomalies in `{chosen_metric}` ({an['anomaly_count']} detected)",
                    f"- **IQR Bounds:** [{an['thresholds']['lower_bound']}, {an['thresholds']['upper_bound']}]",
                ]
                for rec in an["top_anomalies"][:5]:
                    lines.append(
                        f"- Row `{rec['row_index']}`: **{chosen_metric}={rec.get(chosen_metric)}** "
                        f"(distance from median: {rec['severity_score']})"
                    )
                lines.append("\n_(Offline mode)_")
                return "\n".join(lines), trace

    # Data quality check
    if any(k in q for k in ("quality", "missing", "null", "duplicate", "outlier", "clean")):
        quality = call("check_data_quality", {})
        lines = [
            f"### Data Quality Audit (`{toolkit.dataset_name}`)",
            f"- **Quality Score:** {quality['quality_score']}/100",
            f"- **Duplicate Rows:** {quality['duplicate_rows']}",
            f"- **Constant Columns:** {', '.join(quality['constant_columns']) or 'None'}",
            "\n**Missing Values:**",
        ]
        if quality["missing_values"]:
            for col, info in quality["missing_values"].items():
                lines.append(f"- `{col}`: {info['count']} ({info['percent']}%)")
        else:
            lines.append("- None")
        lines.append("\n**IQR Outliers:**")
        if quality["iqr_outliers"]:
            for col, info in quality["iqr_outliers"].items():
                lines.append(
                    f"- `{col}`: {info['count']} ({info['percent']}%) outside "
                    f"[{info['lower_bound']}, {info['upper_bound']}]"
                )
        else:
            lines.append("- None")
        lines.append("\n_(Offline mode)_")
        return "\n".join(lines), trace

    # Correlation / heatmap
    if any(k in q for k in ("correlat", "heatmap", "relationship")):
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(num_cols) < 2:
            return "Dataset has fewer than 2 numeric columns to compute correlations.", trace
        q_out = call("run_pandas_query", {"code": "df.select_dtypes('number').corr().round(3)"})
        chart = call(
            "create_chart",
            {
                "chart_type": "heatmap",
                "title": "Correlation Matrix",
                "filename": "correlation_heatmap.png",
            },
        )
        lines = [
            "### Numeric Correlations",
            "```text",
            q_out.get("output", ""),
            "```",
        ]
        if chart.get("ok"):
            lines.append(f"\nChart saved: `{chart['chart_path']}`")
        lines.append("\n_(Offline mode)_")
        return "\n".join(lines), trace

    # Trend over time
    if any(k in q for k in ("trend", "month", "time", "over time", "growth")) and date_col and metric:
        chosen_metric = next((c for c in df.select_dtypes(include=[np.number]).columns if c.lower() in q), metric)
        q_out = call(
            "run_pandas_query",
            {
                "code": (
                    f"df.set_index('{date_col}')['{chosen_metric}'].resample('ME').sum().round(2)"
                )
            },
        )
        if not q_out.get("ok"):
            q_out = call(
                "run_pandas_query",
                {
                    "code": (
                        f"df.assign(_m=df['{date_col}'].dt.to_period('M')).groupby('_m')['{chosen_metric}'].sum().round(2)"
                    )
                },
            )
        chart = call(
            "create_chart",
            {
                "chart_type": "line",
                "x": date_col,
                "y": chosen_metric,
                "agg": "sum",
                "title": f"Monthly {chosen_metric.title()} Trend",
                "filename": f"monthly_{chosen_metric}_trend.png",
            },
        )
        lines = [
            f"### Monthly `{chosen_metric}` Trend",
            "```text",
            q_out.get("output", ""),
            "```",
        ]
        if chart.get("ok"):
            lines.append(f"\nChart saved: `{chart['chart_path']}`")
        lines.append("\n_(Offline mode)_")
        return "\n".join(lines), trace

    # Default breakdown / overview
    chosen_metric = next((c for c in df.select_dtypes(include=[np.number]).columns if c.lower() in q), metric)
    chosen_dim = next(
        (
            c
            for c in df.columns
            if c not in df.select_dtypes(include=[np.number]).columns
            and not pd.api.types.is_datetime64_any_dtype(df[c])
            and c.lower() in q
        ),
        dim,
    )
    overview = call("get_dataset_overview", {"sample_rows": 3})
    lines = [
        f"### Dataset Overview: `{toolkit.dataset_name}`",
        f"- **Shape:** {overview['rows']} rows × {overview['columns_count']} columns",
    ]
    if chosen_metric and chosen_dim:
        q_out = call(
            "run_pandas_query",
            {
                "code": (
                    f"df.groupby('{chosen_dim}', dropna=False)['{chosen_metric}']"
                    f".agg(['count', 'sum', 'mean']).sort_values('sum', ascending=False).round(2)"
                )
            },
        )
        chart = call(
            "create_chart",
            {
                "chart_type": "bar",
                "x": chosen_dim,
                "y": chosen_metric,
                "agg": "sum",
                "title": f"{chosen_metric.title()} by {chosen_dim.title()}",
                "filename": f"{chosen_metric}_by_{chosen_dim}.png",
            },
        )
        lines.extend([
            f"\n### `{chosen_metric}` Breakdown by `{chosen_dim}`",
            "```text",
            q_out.get("output", ""),
            "```",
        ])
        if chart.get("ok"):
            lines.append(f"\nChart saved: `{chart['chart_path']}`")
    else:
        stats = call("get_summary_statistics", {})
        lines.append(f"\nNumeric columns summarized: {list(stats['numeric'].keys())}")

    lines.append(
        "\n_Tip: Set `GEMINI_API_KEY` in `.env` for full Gemini tool-calling reasoning on any custom question._"
    )
    return "\n".join(lines), trace
