"""Unit and integration tests for the AI Data Analyst Agent."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.agent import DataAnalystAgent
from src.config import PROJECT_ROOT
from src.data_loader import load_dataset
from src.sandbox import execute_pandas_code, validate_code
from src.tools import AnalystToolkit


SAMPLE_CSV = PROJECT_ROOT / "data" / "sample_sales.csv"


class TestDataLoader(unittest.TestCase):
    def test_loads_sample_sales_and_parses_dates(self) -> None:
        df = load_dataset(SAMPLE_CSV)
        self.assertEqual(len(df), 240)
        self.assertIn("order_date", df.columns)
        self.assertTrue(str(df["order_date"].dtype).startswith("datetime64"))

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_dataset(PROJECT_ROOT / "data" / "does_not_exist.csv")

    def test_unsupported_extension_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "data.txt"
            bad.write_text("a,b\n1,2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(bad)


class TestSandbox(unittest.TestCase):
    def setUp(self) -> None:
        self.df = load_dataset(SAMPLE_CSV)

    def test_allows_safe_pandas_query(self) -> None:
        out = execute_pandas_code(
            "result = df.groupby('region')['revenue'].sum().sort_values(ascending=False)",
            self.df,
        )
        self.assertTrue(out["ok"])
        self.assertIn("North", out["output"])

    def test_allows_expression_and_does_not_mutate_source(self) -> None:
        orig_cols = list(self.df.columns)
        out = execute_pandas_code("df['extra'] = 1\ndf['extra'].sum()", self.df)
        self.assertTrue(out["ok"])
        self.assertIn("240", out["output"])
        self.assertEqual(list(self.df.columns), orig_cols)

    def test_blocks_dangerous_code(self) -> None:
        bad_snippets = [
            "import os",
            "from pathlib import Path",
            "open('secret.txt')",
            "eval('1+1')",
            "df.__class__.__bases__",
            "__import__('os')",
        ]
        for code in bad_snippets:
            with self.subTest(code=code):
                with self.assertRaises(ValueError):
                    validate_code(code)


class TestToolkit(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.df = load_dataset(SAMPLE_CSV)
        self.toolkit = AnalystToolkit(
            df=self.df,
            dataset_name="sample_sales.csv",
            charts_dir=root / "charts",
            reports_dir=root / "reports",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_overview_and_summary_stats(self) -> None:
        ov = self.toolkit.get_dataset_overview(sample_rows=3)
        self.assertTrue(ov["ok"])
        self.assertEqual(ov["rows"], 240)
        self.assertEqual(len(ov["sample_rows"]), 3)

        st = self.toolkit.get_summary_statistics(columns=["revenue", "region", "order_date"])
        self.assertTrue(st["ok"])
        self.assertIn("revenue", st["numeric"])
        self.assertIn("region", st["categorical"])
        self.assertIn("order_date", st["datetime"])

    def test_data_quality_detects_quirks(self) -> None:
        q = self.toolkit.check_data_quality()
        self.assertTrue(q["ok"])
        self.assertEqual(q["duplicate_rows"], 2)
        self.assertIn("customer_rating", q["missing_values"])
        self.assertIn("discount", q["missing_values"])
        self.assertIn("region", q["missing_values"])
        self.assertTrue(len(q["iqr_outliers"]) >= 1)

    def test_create_charts_and_report(self) -> None:
        specs = [
            {"chart_type": "bar", "x": "region", "y": "revenue", "title": "Revenue by Region"},
            {"chart_type": "line", "x": "order_date", "y": "revenue", "title": "Monthly Revenue"},
            {"chart_type": "scatter", "x": "discount", "y": "profit", "hue": "category", "title": "Discount vs Profit"},
            {"chart_type": "hist", "x": "customer_rating", "title": "Ratings Dist"},
            {"chart_type": "box", "x": "category", "y": "profit", "title": "Profit by Category"},
            {"chart_type": "heatmap", "title": "Correlations"},
            {"chart_type": "pie", "x": "channel", "y": "revenue", "title": "Channel Share"},
        ]
        for spec in specs:
            with self.subTest(chart_type=spec["chart_type"]):
                res = self.toolkit.create_chart(**spec)
                self.assertTrue(res["ok"], res.get("error"))
                self.assertTrue(Path(res["chart_path"]).is_file())

        rep = self.toolkit.save_insight_report("Test Report", "## Summary\nAll good.", "test_report.md")
        self.assertTrue(rep["ok"])
        self.assertTrue(Path(rep["report_path"]).is_file())

        charts, reports = self.toolkit.get_turn_artifacts()
        self.assertEqual(len(charts), len(specs))
        self.assertEqual(len(reports), 1)

    def test_function_declarations_have_schemas(self) -> None:
        decls = self.toolkit.get_function_declarations()
        names = {d["name"] for d in decls}
        self.assertEqual(
            names,
            {
                "get_dataset_overview",
                "get_summary_statistics",
                "check_data_quality",
                "detect_anomalies",
                "forecast_metric",
                "run_pandas_query",
                "create_chart",
                "save_insight_report",
            },
        )

    def test_detect_anomalies_and_forecast_and_suggestions(self) -> None:
        an = self.toolkit.detect_anomalies("profit", method="iqr", top_n=5)
        self.assertTrue(an["ok"])
        self.assertGreaterEqual(an["anomaly_count"], 1)
        self.assertGreaterEqual(len(an["top_anomalies"]), 1)

        fc = self.toolkit.forecast_metric("order_date", "revenue", periods=3, freq="M", create_plot=True)
        self.assertTrue(fc["ok"], fc.get("error"))
        self.assertEqual(len(fc["forecast"]), 3)
        self.assertTrue(Path(fc["chart_path"]).is_file())

        suggestions = self.toolkit.suggest_questions(max_items=6)
        self.assertGreaterEqual(len(suggestions), 4)


class TestAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.df = load_dataset(SAMPLE_CSV)
        self.toolkit = AnalystToolkit(
            df=self.df,
            dataset_name="sample_sales.csv",
            charts_dir=root / "charts",
            reports_dir=root / "reports",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_offline_full_report(self) -> None:
        agent = DataAnalystAgent(toolkit=self.toolkit, offline=True)
        resp = agent.ask("Give me a full EDA report")
        self.assertEqual(resp.mode, "offline")
        self.assertIn("Data Quality Score", resp.answer)
        self.assertGreaterEqual(len(resp.charts), 2)
        self.assertEqual(len(resp.reports), 1)
        self.assertTrue(Path(resp.reports[0]).is_file())

    def test_offline_quality_and_trend_and_corr(self) -> None:
        agent = DataAnalystAgent(toolkit=self.toolkit, offline=True)
        q_resp = agent.ask("Check data quality and outliers")
        self.assertIn("Duplicate Rows", q_resp.answer)
        t_resp = agent.ask("Show monthly revenue trend")
        self.assertGreaterEqual(len(t_resp.charts), 1)
        c_resp = agent.ask("Show correlations")
        self.assertGreaterEqual(len(c_resp.charts), 1)

    def test_gemini_tool_calling_loop_mocked(self) -> None:
        agent = DataAnalystAgent(toolkit=self.toolkit, api_key="fake-key-for-test", offline=False)

        # Turn 1: model requests check_data_quality
        fc_part = SimpleNamespace(
            function_call=SimpleNamespace(name="check_data_quality", args={}),
            text=None,
        )
        first_resp = SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[fc_part]))]
        )
        # Turn 2: model returns final answer
        text_part = SimpleNamespace(
            function_call=None,
            text="Found 2 duplicate rows and missing values in 3 columns.",
        )
        second_resp = SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[text_part]))]
        )

        calls = {"n": 0}

        def fake_generate_content(**kwargs):
            calls["n"] += 1
            return first_resp if calls["n"] == 1 else second_resp

        agent._client = SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate_content))
        resp = agent.ask("Audit the data quality")
        self.assertEqual(resp.mode, "gemini")
        self.assertEqual(calls["n"], 2)
        self.assertEqual(len(resp.tool_trace), 1)
        self.assertEqual(resp.tool_trace[0]["tool"], "check_data_quality")
        self.assertTrue(resp.tool_trace[0]["ok"])
        self.assertIn("2 duplicate rows", resp.answer)

    def test_offline_forecast_and_anomalies(self) -> None:
        agent = DataAnalystAgent(toolkit=self.toolkit, offline=True)
        f_resp = agent.ask("Forecast revenue for the next 3 months")
        self.assertIn("Linear Trend Forecast", f_resp.answer)
        self.assertGreaterEqual(len(f_resp.charts), 1)
        a_resp = agent.ask("Detect anomalies in profit")
        self.assertIn("Top Anomalies", a_resp.answer)

    def test_gemini_error_handled_gracefully(self) -> None:
        agent = DataAnalystAgent(toolkit=self.toolkit, api_key="fake-key", offline=False)

        def boom(**kwargs):
            raise RuntimeError("404 NOT_FOUND model missing")

        agent._client = SimpleNamespace(models=SimpleNamespace(generate_content=boom))
        resp = agent.ask("Hello")
        self.assertEqual(resp.mode, "gemini_error")
        self.assertIn("gemini-3.5-flash-lite", resp.answer)


if __name__ == "__main__":
    unittest.main()
