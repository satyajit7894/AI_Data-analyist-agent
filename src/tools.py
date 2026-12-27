"""Analysis, visualization, and reporting tools exposed to the agent."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .sandbox import execute_pandas_code


PALETTE = ["#2563EB", "#0D9488", "#F59E0B", "#EF4444", "#7C3AED", "#EC4899", "#4B5563"]
SUPPORTED_CHART_TYPES = {"bar", "line", "scatter", "hist", "box", "heatmap", "pie"}
SUPPORTED_AGGS = {"sum", "mean", "median", "count", "min", "max", "none"}


def _sanitize_filename(name: str, default_ext: str) -> str:
    """Turn an arbitrary filename/title into a safe basename with extension."""
    stem = Path(name).stem
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_").lower()
    if not stem:
        stem = f"artifact_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return f"{stem}{default_ext}"


def _style_axes(ax: plt.Axes) -> None:
    """Apply clean, modern styling to a matplotlib axis."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.tick_params(colors="#334155", labelsize=9)


class AnalystToolkit:
    """Stateful toolkit operating on a loaded pandas DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        charts_dir: Path,
        reports_dir: Path,
        max_result_chars: int = 8000,
    ) -> None:
        self.df = df.copy()
        self.dataset_name = dataset_name
        self.charts_dir = Path(charts_dir)
        self.reports_dir = Path(reports_dir)
        self.charts_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.max_result_chars = max_result_chars
        self._turn_charts: list[str] = []
        self._turn_reports: list[str] = []

    def reset_turn_artifacts(self) -> None:
        """Clear artifact lists at the start of a new user turn."""
        self._turn_charts.clear()
        self._turn_reports.clear()

    def get_turn_artifacts(self) -> tuple[list[str], list[str]]:
        """Return copies of charts and reports generated during the current turn."""
        return list(self._turn_charts), list(self._turn_reports)

    def get_schema_summary(self) -> str:
        """Compact schema string injected into the system prompt."""
        lines = [
            f"Dataset: {self.dataset_name}",
            f"Shape: {self.df.shape[0]} rows x {self.df.shape[1]} columns",
            "Columns:",
        ]
        for col in self.df.columns:
            dtype = str(self.df[col].dtype)
            missing = int(self.df[col].isna().sum())
            nunique = int(self.df[col].nunique(dropna=True))
            lines.append(f"  - {col} ({dtype}) | unique={nunique}, missing={missing}")
        return "\n".join(lines)

    def suggest_questions(self, max_items: int = 6) -> list[str]:
        """Generate smart, dataset-aware starter questions from the loaded schema."""
        num_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        dt_cols = [c for c in self.df.columns if pd.api.types.is_datetime64_any_dtype(self.df[c])]
        cat_cols = [
            c
            for c in self.df.columns
            if c not in num_cols
            and c not in dt_cols
            and 2 <= self.df[c].nunique(dropna=True) <= 25
        ]

        primary_metric = next(
            (c for c in num_cols if any(k in c.lower() for k in ("revenue", "sales", "amount", "profit", "total", "value"))),
            num_cols[0] if num_cols else None,
        )
        secondary_metric = next(
            (c for c in num_cols if c != primary_metric and any(k in c.lower() for k in ("profit", "margin", "rating", "cost", "discount", "units"))),
            num_cols[1] if len(num_cols) > 1 else None,
        )
        primary_dim = next(
            (c for c in cat_cols if any(k in c.lower() for k in ("region", "category", "segment", "channel", "department", "country"))),
            cat_cols[0] if cat_cols else None,
        )
        dt_col = dt_cols[0] if dt_cols else None

        suggestions: list[str] = [
            "Give me a full EDA report with key charts and recommendations."
        ]
        if primary_metric and primary_dim:
            suggestions.append(f"Compare total and average {primary_metric} by {primary_dim} with a bar chart.")
        if primary_metric and dt_col:
            suggestions.append(f"Show the monthly {primary_metric} trend and forecast the next 3 months.")
        if primary_metric:
            suggestions.append(f"Detect the top anomalies in {primary_metric} and explain what stands out.")
        if primary_metric and secondary_metric:
            suggestions.append(f"Analyze the relationship between {secondary_metric} and {primary_metric} with a scatter plot.")
        suggestions.append("Audit data quality: missing values, duplicates, and outliers.")
        return suggestions[:max_items]

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    def get_dataset_overview(self, sample_rows: int = 5) -> dict[str, Any]:
        """Return shape, column types, memory usage, and sample rows."""
        sample_rows = max(1, min(int(sample_rows), 20))
        columns = [
            {
                "name": str(col),
                "dtype": str(self.df[col].dtype),
                "non_null": int(self.df[col].notna().sum()),
                "missing": int(self.df[col].isna().sum()),
                "unique": int(self.df[col].nunique(dropna=True)),
            }
            for col in self.df.columns
        ]
        head_df = self.df.head(sample_rows).copy()
        for col in head_df.columns:
            if pd.api.types.is_datetime64_any_dtype(head_df[col]):
                head_df[col] = head_df[col].dt.strftime("%Y-%m-%d").fillna("")

        return {
            "ok": True,
            "dataset_name": self.dataset_name,
            "rows": int(self.df.shape[0]),
            "columns_count": int(self.df.shape[1]),
            "memory_kb": round(float(self.df.memory_usage(deep=True).sum()) / 1024.0, 2),
            "columns": columns,
            "sample_rows": head_df.fillna("NULL").to_dict(orient="records"),
        }

    def get_summary_statistics(self, columns: list[str] | None = None) -> dict[str, Any]:
        """Return descriptive statistics for numeric, categorical, and datetime columns."""
        if columns:
            missing_cols = [c for c in columns if c not in self.df.columns]
            if missing_cols:
                return {
                    "ok": False,
                    "error": f"Unknown column(s): {missing_cols}. Available: {list(self.df.columns)}",
                }
            sub = self.df[columns]
        else:
            sub = self.df

        numeric_cols = sub.select_dtypes(include=[np.number]).columns.tolist()
        dt_cols = [c for c in sub.columns if pd.api.types.is_datetime64_any_dtype(sub[c])]
        cat_cols = [c for c in sub.columns if c not in numeric_cols and c not in dt_cols]

        result: dict[str, Any] = {
            "ok": True,
            "numeric": {},
            "categorical": {},
            "datetime": {},
        }

        for col in numeric_cols:
            s = sub[col].dropna()
            if s.empty:
                continue
            result["numeric"][col] = {
                "count": int(s.count()),
                "mean": round(float(s.mean()), 4),
                "std": round(float(s.std()), 4) if len(s) > 1 else 0.0,
                "min": round(float(s.min()), 4),
                "p25": round(float(s.quantile(0.25)), 4),
                "median": round(float(s.median()), 4),
                "p75": round(float(s.quantile(0.75)), 4),
                "max": round(float(s.max()), 4),
                "sum": round(float(s.sum()), 4),
                "skew": round(float(s.skew()), 4) if len(s) > 2 else 0.0,
            }

        for col in cat_cols:
            vc = sub[col].value_counts(dropna=True).head(5)
            result["categorical"][col] = {
                "unique": int(sub[col].nunique(dropna=True)),
                "missing": int(sub[col].isna().sum()),
                "top_values": {str(k): int(v) for k, v in vc.items()},
            }

        for col in dt_cols:
            s = sub[col].dropna()
            if s.empty:
                continue
            result["datetime"][col] = {
                "min": s.min().strftime("%Y-%m-%d"),
                "max": s.max().strftime("%Y-%m-%d"),
                "span_days": int((s.max() - s.min()).days),
                "missing": int(sub[col].isna().sum()),
            }

        return result

    def check_data_quality(self) -> dict[str, Any]:
        """Audit missing values, duplicates, constant columns, and IQR outliers."""
        total_rows = len(self.df)
        missing_report = {}
        for col in self.df.columns:
            cnt = int(self.df[col].isna().sum())
            if cnt > 0:
                missing_report[col] = {
                    "count": cnt,
                    "percent": round((cnt / total_rows) * 100, 2),
                }

        duplicate_rows = int(self.df.duplicated().sum())
        constant_cols = [
            col for col in self.df.columns if self.df[col].nunique(dropna=False) <= 1
        ]

        outliers: dict[str, Any] = {}
        for col in self.df.select_dtypes(include=[np.number]).columns:
            s = self.df[col].dropna()
            if len(s) < 8:
                continue
            q1 = float(s.quantile(0.25))
            q3 = float(s.quantile(0.75))
            iqr = q3 - q1
            if iqr == 0:
                continue
            low = q1 - 1.5 * iqr
            high = q3 + 1.5 * iqr
            mask = (s < low) | (s > high)
            cnt = int(mask.sum())
            if cnt > 0:
                outliers[col] = {
                    "count": cnt,
                    "percent": round((cnt / len(s)) * 100, 2),
                    "lower_bound": round(low, 4),
                    "upper_bound": round(high, 4),
                    "min_outlier": round(float(s[mask].min()), 4),
                    "max_outlier": round(float(s[mask].max()), 4),
                }

        quality_score = 100.0
        quality_score -= min(30.0, (sum(v["count"] for v in missing_report.values()) / max(1, total_rows * len(self.df.columns))) * 200)
        quality_score -= min(20.0, (duplicate_rows / max(1, total_rows)) * 100)
        quality_score -= min(20.0, len(constant_cols) * 10)
        quality_score -= min(15.0, len(outliers) * 3)

        return {
            "ok": True,
            "quality_score": round(max(0.0, quality_score), 1),
            "total_rows": total_rows,
            "missing_values": missing_report,
            "duplicate_rows": duplicate_rows,
            "constant_columns": constant_cols,
            "iqr_outliers": outliers,
        }

    def run_pandas_query(self, code: str) -> dict[str, Any]:
        """Run a validated pandas analysis snippet against df."""
        try:
            return execute_pandas_code(code, self.df, max_chars=self.max_result_chars)
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def create_chart(
        self,
        chart_type: str,
        title: str,
        x: str | None = None,
        y: str | None = None,
        hue: str | None = None,
        agg: str = "sum",
        top_n: int = 12,
        filename: str | None = None,
    ) -> dict[str, Any]:
        """Create and save a publication-style chart under outputs/charts/."""
        ctype = str(chart_type).lower().strip()
        if ctype not in SUPPORTED_CHART_TYPES:
            return {
                "ok": False,
                "error": f"Unsupported chart_type '{ctype}'. Choose from {sorted(SUPPORTED_CHART_TYPES)}.",
            }
        agg_mode = str(agg or "sum").lower().strip()
        if agg_mode not in SUPPORTED_AGGS:
            return {
                "ok": False,
                "error": f"Unsupported agg '{agg_mode}'. Choose from {sorted(SUPPORTED_AGGS)}.",
            }

        for col_arg in (x, y, hue):
            if col_arg and col_arg not in self.df.columns:
                return {
                    "ok": False,
                    "error": f"Column '{col_arg}' not found. Available: {list(self.df.columns)}",
                }

        top_n = max(3, min(int(top_n or 12), 30))
        safe_name = _sanitize_filename(filename or title or f"{ctype}_chart", ".png")
        out_path = self.charts_dir / safe_name

        fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        try:
            if ctype == "heatmap":
                num_df = self.df.select_dtypes(include=[np.number])
                if num_df.shape[1] < 2:
                    raise ValueError("Need at least 2 numeric columns for a correlation heatmap.")
                corr = num_df.corr()
                im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
                ax.set_xticks(range(len(corr.columns)))
                ax.set_yticks(range(len(corr.columns)))
                ax.set_xticklabels(corr.columns, rotation=35, ha="right", fontsize=9)
                ax.set_yticklabels(corr.columns, fontsize=9)
                for i in range(len(corr.columns)):
                    for j in range(len(corr.columns)):
                        val = corr.values[i, j]
                        txt_color = "white" if abs(val) > 0.55 else "#1E293B"
                        ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8)
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar.ax.tick_params(labelsize=8)

            elif ctype == "bar":
                if not x:
                    raise ValueError("'x' column is required for bar chart.")
                if y and agg_mode != "none":
                    if hue:
                        grouped = self.df.groupby([x, hue], dropna=False)[y].agg(agg_mode).unstack(fill_value=0)
                        top_idx = grouped.sum(axis=1).sort_values(ascending=False).head(top_n).index
                        grouped = grouped.loc[top_idx]
                        grouped.index = ["Missing" if pd.isna(v) else str(v) for v in grouped.index]
                        grouped.columns = ["Missing" if pd.isna(v) else str(v) for v in grouped.columns]
                        grouped.plot(kind="bar", ax=ax, color=PALETTE[: len(grouped.columns)], width=0.78)
                        ax.legend(title=hue, frameon=False, fontsize=8)
                    else:
                        grouped = (
                            self.df.groupby(x, dropna=False)[y]
                            .agg(agg_mode)
                            .sort_values(ascending=False)
                            .head(top_n)
                        )
                        x_labels = ["Missing" if pd.isna(v) else str(v) for v in grouped.index]
                        bars = ax.bar(x_labels, grouped.values, color=PALETTE[0], width=0.65)
                        for bar in bars:
                            val = bar.get_height()
                            ax.text(
                                bar.get_x() + bar.get_width() / 2,
                                val,
                                f"{val:,.0f}" if abs(val) >= 10 else f"{val:.2f}",
                                ha="center",
                                va="bottom",
                                fontsize=8,
                                color="#334155",
                            )
                    ax.set_ylabel(f"{agg_mode.capitalize()} of {y}")
                else:
                    counts = self.df[x].fillna("Missing").astype(str).value_counts().head(top_n)
                    ax.bar(counts.index, counts.values, color=PALETTE[0], width=0.65)
                    ax.set_ylabel("Count")
                ax.set_xlabel(x)
                plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
                _style_axes(ax)

            elif ctype == "line":
                if not x or not y:
                    raise ValueError("'x' and 'y' columns are required for line chart.")
                plot_df = self.df.copy()
                if pd.api.types.is_datetime64_any_dtype(plot_df[x]):
                    plot_df["_period"] = plot_df[x].dt.to_period("M").dt.to_timestamp()
                    x_col = "_period"
                else:
                    x_col = x
                if hue:
                    for idx, (label, grp) in enumerate(plot_df.groupby(hue, dropna=False)):
                        series = grp.groupby(x_col)[y].agg(agg_mode if agg_mode != "none" else "sum").sort_index()
                        ax.plot(series.index, series.values, marker="o", linewidth=2.2, color=PALETTE[idx % len(PALETTE)], label=str(label))
                    ax.legend(title=hue, frameon=False, fontsize=8)
                else:
                    series = plot_df.groupby(x_col)[y].agg(agg_mode if agg_mode != "none" else "sum").sort_index()
                    ax.plot(series.index, series.values, marker="o", linewidth=2.4, color=PALETTE[0])
                    ax.fill_between(series.index, series.values, alpha=0.08, color=PALETTE[0])
                ax.set_xlabel(x)
                ax.set_ylabel(f"{agg_mode.capitalize() if agg_mode != 'none' else 'Value'} of {y}")
                plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
                _style_axes(ax)

            elif ctype == "scatter":
                if not x or not y:
                    raise ValueError("'x' and 'y' columns are required for scatter chart.")
                if hue:
                    for idx, (label, grp) in enumerate(self.df.groupby(hue, dropna=False)):
                        ax.scatter(grp[x], grp[y], alpha=0.72, s=38, color=PALETTE[idx % len(PALETTE)], label=str(label), edgecolors="white", linewidth=0.4)
                    ax.legend(title=hue, frameon=False, fontsize=8)
                else:
                    ax.scatter(self.df[x], self.df[y], alpha=0.72, s=38, color=PALETTE[0], edgecolors="white", linewidth=0.4)
                ax.set_xlabel(x)
                ax.set_ylabel(y)
                _style_axes(ax)

            elif ctype == "hist":
                if not x:
                    raise ValueError("'x' column is required for histogram.")
                vals = self.df[x].dropna()
                ax.hist(vals, bins=min(25, max(8, int(np.sqrt(len(vals))))), color=PALETTE[1], edgecolor="white", alpha=0.88)
                ax.axvline(vals.mean(), color=PALETTE[3], linestyle="--", linewidth=1.6, label=f"Mean: {vals.mean():,.2f}")
                ax.axvline(vals.median(), color=PALETTE[2], linestyle="-.", linewidth=1.6, label=f"Median: {vals.median():,.2f}")
                ax.legend(frameon=False, fontsize=8)
                ax.set_xlabel(x)
                ax.set_ylabel("Frequency")
                _style_axes(ax)

            elif ctype == "box":
                if not y and not x:
                    raise ValueError("Specify 'y' (numeric) and optionally 'x' (category) for box plot.")
                val_col = y or x
                if x and y:
                    groups = []
                    labels = []
                    for label, grp in self.df.groupby(x, dropna=False):
                        vals = grp[y].dropna().values
                        if len(vals) > 0:
                            groups.append(vals)
                            labels.append("Missing" if pd.isna(label) else str(label))
                    groups = groups[:top_n]
                    labels = labels[:top_n]
                    bp = ax.boxplot(groups, tick_labels=labels, patch_artist=True)
                    for idx, patch in enumerate(bp["boxes"]):
                        patch.set_facecolor(PALETTE[idx % len(PALETTE)])
                        patch.set_alpha(0.65)
                    ax.set_xlabel(x)
                    ax.set_ylabel(y)
                    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
                else:
                    bp = ax.boxplot(self.df[val_col].dropna().values, patch_artist=True)
                    bp["boxes"][0].set_facecolor(PALETTE[0])
                    bp["boxes"][0].set_alpha(0.65)
                    ax.set_ylabel(val_col)
                _style_axes(ax)

            elif ctype == "pie":
                if not x:
                    raise ValueError("'x' column is required for pie chart.")
                if y and agg_mode != "none":
                    series = self.df.groupby(x, dropna=False)[y].agg(agg_mode).sort_values(ascending=False)
                else:
                    series = self.df[x].fillna("Missing").value_counts()
                series = series[series > 0]
                if len(series) > 6:
                    top_s = series.head(5)
                    other = pd.Series({"Other": series.iloc[5:].sum()})
                    series = pd.concat([top_s, other])
                ax.pie(
                    series.values,
                    labels=[str(k) for k in series.index],
                    autopct="%1.1f%%",
                    startangle=140,
                    colors=PALETTE[: len(series)],
                    wedgeprops={"edgecolor": "white", "linewidth": 1.2},
                    textprops={"fontsize": 9, "color": "#1E293B"},
                )
                ax.set_aspect("equal")

            ax.set_title(title, fontsize=13, fontweight="bold", color="#0F172A", pad=12)
            fig.tight_layout()
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
        except Exception as exc:
            plt.close(fig)
            return {"ok": False, "error": f"Failed to create chart: {exc}"}
        finally:
            plt.close(fig)

        path_str = str(out_path.resolve())
        if path_str not in self._turn_charts:
            self._turn_charts.append(path_str)

        return {"ok": True, "chart_path": path_str, "filename": out_path.name, "title": title}

    def detect_anomalies(
        self,
        column: str,
        method: str = "iqr",
        top_n: int = 10,
    ) -> dict[str, Any]:
        """Identify exact anomalous rows in a numeric column using IQR or Z-score."""
        if column not in self.df.columns:
            return {"ok": False, "error": f"Column '{column}' not found. Available: {list(self.df.columns)}"}
        if not pd.api.types.is_numeric_dtype(self.df[column]):
            return {"ok": False, "error": f"Column '{column}' must be numeric for anomaly detection."}

        mode = str(method or "iqr").lower().strip()
        top_n = max(1, min(int(top_n or 10), 25))
        s = self.df[column].dropna()
        if len(s) < 8:
            return {"ok": False, "error": f"Need at least 8 non-null values in '{column}'."}

        if mode == "zscore":
            std = float(s.std())
            if std == 0:
                return {"ok": True, "column": column, "method": "zscore", "anomaly_count": 0, "anomalies": []}
            mean = float(s.mean())
            scores = (self.df[column] - mean).abs() / std
            mask = scores > 3.0
            threshold_info = {"mean": round(mean, 4), "std": round(std, 4), "z_cutoff": 3.0}
            anomalies_df = self.df.loc[mask].copy()
            anomalies_df["_severity"] = scores.loc[mask].round(2)
        else:
            mode = "iqr"
            q1 = float(s.quantile(0.25))
            q3 = float(s.quantile(0.75))
            iqr = q3 - q1
            if iqr == 0:
                return {"ok": True, "column": column, "method": "iqr", "anomaly_count": 0, "anomalies": []}
            low = q1 - 1.5 * iqr
            high = q3 + 1.5 * iqr
            mask = (self.df[column] < low) | (self.df[column] > high)
            threshold_info = {"lower_bound": round(low, 4), "upper_bound": round(high, 4)}
            anomalies_df = self.df.loc[mask].copy()
            anomalies_df["_severity"] = (self.df.loc[mask, column] - float(s.median())).abs().round(2)

        anomalies_df = anomalies_df.sort_values("_severity", ascending=False).head(top_n)
        records = []
        for idx, row in anomalies_df.iterrows():
            rec: dict[str, Any] = {"row_index": int(idx) if isinstance(idx, (int, np.integer)) else str(idx)}
            for col in self.df.columns[:8]:
                val = row[col]
                if pd.isna(val):
                    rec[col] = None
                elif pd.api.types.is_datetime64_any_dtype(self.df[col]):
                    rec[col] = pd.Timestamp(val).strftime("%Y-%m-%d")
                elif isinstance(val, (np.floating, float)):
                    rec[col] = round(float(val), 4)
                elif isinstance(val, (np.integer, int)):
                    rec[col] = int(val)
                else:
                    rec[col] = str(val)
            rec["severity_score"] = float(row["_severity"])
            records.append(rec)

        return {
            "ok": True,
            "column": column,
            "method": mode,
            "anomaly_count": int(mask.sum()),
            "thresholds": threshold_info,
            "top_anomalies": records,
        }

    def forecast_metric(
        self,
        date_column: str,
        metric_column: str,
        periods: int = 3,
        freq: str = "M",
        create_plot: bool = True,
        filename: str | None = None,
    ) -> dict[str, Any]:
        """Forecast a numeric metric over time using a linear trend model."""
        if date_column not in self.df.columns:
            return {"ok": False, "error": f"Date column '{date_column}' not found."}
        if metric_column not in self.df.columns:
            return {"ok": False, "error": f"Metric column '{metric_column}' not found."}
        if not pd.api.types.is_numeric_dtype(self.df[metric_column]):
            return {"ok": False, "error": f"Metric column '{metric_column}' must be numeric."}

        periods = max(1, min(int(periods or 3), 12))
        freq_key = str(freq or "M").upper().strip()
        if freq_key not in {"M", "W", "D"}:
            freq_key = "M"

        dates = pd.to_datetime(self.df[date_column], errors="coerce")
        temp = pd.DataFrame({"_dt": dates, "_val": self.df[metric_column]}).dropna()
        if temp.empty:
            return {"ok": False, "error": f"No valid date/value pairs for '{date_column}' and '{metric_column}'."}

        temp["_period"] = temp["_dt"].dt.to_period(freq_key)
        series = temp.groupby("_period")["_val"].sum().sort_index()
        if len(series) < 3:
            return {"ok": False, "error": f"Need at least 3 historical periods to forecast (found {len(series)})."}

        x_hist = np.arange(len(series), dtype=float)
        y_hist = series.values.astype(float)
        slope, intercept = np.polyfit(x_hist, y_hist, deg=1)
        y_fit = slope * x_hist + intercept

        ss_res = float(np.sum((y_hist - y_fit) ** 2))
        ss_tot = float(np.sum((y_hist - y_hist.mean()) ** 2))
        r_squared = round(1.0 - (ss_res / ss_tot), 4) if ss_tot > 0 else 0.0

        last_period = series.index[-1]
        future_periods = [last_period + i for i in range(1, periods + 1)]
        x_future = np.arange(len(series), len(series) + periods, dtype=float)
        y_future = np.maximum(0.0, slope * x_future + intercept)

        forecast_items = [
            {"period": str(p), "forecast": round(float(v), 2)}
            for p, v in zip(future_periods, y_future)
        ]

        chart_path = None
        if create_plot:
            safe_name = _sanitize_filename(filename or f"forecast_{metric_column}", ".png")
            out_path = self.charts_dir / safe_name
            fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=150)
            fig.patch.set_facecolor("white")
            ax.set_facecolor("white")

            hist_labels = [str(p) for p in series.index]
            fut_labels = [str(p) for p in future_periods]
            all_x = np.arange(len(series) + periods)

            ax.plot(x_hist, y_hist, marker="o", linewidth=2.3, color=PALETTE[0], label="Historical Actual")
            ax.plot(x_hist, y_fit, linestyle=":", linewidth=1.6, color=PALETTE[6], alpha=0.8, label=f"Trend Fit (R²={r_squared:.2f})")
            ax.plot(
                np.concatenate(([x_hist[-1]], x_future)),
                np.concatenate(([y_hist[-1]], y_future)),
                marker="s",
                linestyle="--",
                linewidth=2.3,
                color=PALETTE[2],
                label=f"Forecast (+{periods} {freq_key})",
            )
            ax.set_xticks(all_x)
            ax.set_xticklabels(hist_labels + fut_labels, rotation=35, ha="right", fontsize=8.5)
            ax.set_title(f"{metric_column.title()} Linear Trend Forecast ({periods} Periods Ahead)", fontsize=12.5, fontweight="bold", color="#0F172A", pad=12)
            ax.set_ylabel(metric_column)
            ax.legend(frameon=False, fontsize=8.5)
            _style_axes(ax)
            fig.tight_layout()
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)

            chart_path = str(out_path.resolve())
            if chart_path not in self._turn_charts:
                self._turn_charts.append(chart_path)

        direction = "upward" if slope > 0 else "downward" if slope < 0 else "flat"
        return {
            "ok": True,
            "date_column": date_column,
            "metric_column": metric_column,
            "frequency": freq_key,
            "historical_periods": len(series),
            "slope_per_period": round(float(slope), 2),
            "trend_direction": direction,
            "r_squared": r_squared,
            "forecast": forecast_items,
            "chart_path": chart_path,
            "note": "Simple linear trend projection — verify seasonality and external drivers before business planning.",
        }

    def save_insight_report(
        self,
        title: str,
        markdown_content: str,
        filename: str | None = None,
    ) -> dict[str, Any]:
        """Save a structured Markdown report under outputs/reports/."""
        safe_name = _sanitize_filename(filename or title, ".md")
        out_path = self.reports_dir / safe_name
        header = f"# {title}\n\n_Dataset: {self.dataset_name} | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}_\n\n"
        body = markdown_content.strip()
        full_text = body if body.startswith("# ") else header + body + "\n"
        out_path.write_text(full_text, encoding="utf-8")

        path_str = str(out_path.resolve())
        if path_str not in self._turn_reports:
            self._turn_reports.append(path_str)
        return {"ok": True, "report_path": path_str, "filename": out_path.name}

    # ------------------------------------------------------------------
    # Dispatch & Gemini tool schema declarations
    # ------------------------------------------------------------------

    def dispatch(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Invoke a tool by name with JSON arguments."""
        args = arguments or {}
        handlers = {
            "get_dataset_overview": self.get_dataset_overview,
            "get_summary_statistics": self.get_summary_statistics,
            "check_data_quality": self.check_data_quality,
            "detect_anomalies": self.detect_anomalies,
            "forecast_metric": self.forecast_metric,
            "run_pandas_query": self.run_pandas_query,
            "create_chart": self.create_chart,
            "save_insight_report": self.save_insight_report,
        }
        if name not in handlers:
            return {"ok": False, "error": f"Unknown tool '{name}'."}
        try:
            return handlers[name](**args)
        except TypeError as exc:
            return {"ok": False, "error": f"Invalid arguments for '{name}': {exc}"}
        except Exception as exc:
            return {"ok": False, "error": f"Tool '{name}' failed: {type(exc).__name__}: {exc}"}

    @staticmethod
    def get_function_declarations() -> list[dict[str, Any]]:
        """Return JSON-schema function declarations compatible with google-genai."""
        return [
            {
                "name": "get_dataset_overview",
                "description": "Inspect dataset shape, column names, data types, missing counts, memory usage, and sample rows.",
                "parameters_json_schema": {
                    "type": "object",
                    "properties": {
                        "sample_rows": {
                            "type": "integer",
                            "description": "Number of sample rows to return (1-20, default 5).",
                        }
                    },
                },
            },
            {
                "name": "get_summary_statistics",
                "description": "Compute descriptive statistics for numeric, categorical, and datetime columns.",
                "parameters_json_schema": {
                    "type": "object",
                    "properties": {
                        "columns": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional list of specific column names to summarize.",
                        }
                    },
                },
            },
            {
                "name": "check_data_quality",
                "description": "Audit missing values, duplicate rows, constant columns, and IQR outliers across numeric columns.",
                "parameters_json_schema": {"type": "object", "properties": {}},
            },
            {
                "name": "detect_anomalies",
                "description": "Find the exact anomalous rows in a numeric column using IQR or Z-score thresholding.",
                "parameters_json_schema": {
                    "type": "object",
                    "properties": {
                        "column": {"type": "string", "description": "Numeric column name to inspect."},
                        "method": {
                            "type": "string",
                            "enum": ["iqr", "zscore"],
                            "description": "Detection method (default 'iqr').",
                        },
                        "top_n": {
                            "type": "integer",
                            "description": "Maximum anomalous rows to return (1-25, default 10).",
                        },
                    },
                    "required": ["column"],
                },
            },
            {
                "name": "forecast_metric",
                "description": "Forecast a numeric metric forward in time using a linear trend model and optionally plot it.",
                "parameters_json_schema": {
                    "type": "object",
                    "properties": {
                        "date_column": {"type": "string", "description": "Date/timestamp column name."},
                        "metric_column": {"type": "string", "description": "Numeric metric column to forecast."},
                        "periods": {
                            "type": "integer",
                            "description": "Number of future periods to forecast (1-12, default 3).",
                        },
                        "freq": {
                            "type": "string",
                            "enum": ["M", "W", "D"],
                            "description": "Aggregation frequency: M (monthly), W (weekly), D (daily).",
                        },
                        "create_plot": {
                            "type": "boolean",
                            "description": "Whether to save a historical + forecast PNG chart (default true).",
                        },
                        "filename": {
                            "type": "string",
                            "description": "Optional output filename without directory.",
                        },
                    },
                    "required": ["date_column", "metric_column"],
                },
            },
            {
                "name": "run_pandas_query",
                "description": (
                    "Execute a restricted Python/pandas snippet against a copy of `df` (with `pd` and `np` available). "
                    "Assign the final output to `result` or leave an expression on the last line. No imports allowed."
                ),
                "parameters_json_schema": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Python/pandas code snippet to run.",
                        }
                    },
                    "required": ["code"],
                },
            },
            {
                "name": "create_chart",
                "description": "Generate and save a chart image (PNG) to outputs/charts/.",
                "parameters_json_schema": {
                    "type": "object",
                    "properties": {
                        "chart_type": {
                            "type": "string",
                            "enum": sorted(SUPPORTED_CHART_TYPES),
                            "description": "Type of chart to generate.",
                        },
                        "title": {"type": "string", "description": "Chart title."},
                        "x": {"type": "string", "description": "Column name for x-axis (or category for pie)."},
                        "y": {"type": "string", "description": "Column name for y-axis (numeric value)."},
                        "hue": {"type": "string", "description": "Optional grouping/color column."},
                        "agg": {
                            "type": "string",
                            "enum": sorted(SUPPORTED_AGGS),
                            "description": "Aggregation method for bar/line/pie charts (default 'sum').",
                        },
                        "top_n": {
                            "type": "integer",
                            "description": "Maximum categories to show (default 12).",
                        },
                        "filename": {
                            "type": "string",
                            "description": "Optional output filename without directory.",
                        },
                    },
                    "required": ["chart_type", "title"],
                },
            },
            {
                "name": "save_insight_report",
                "description": "Save a structured Markdown executive insight report to outputs/reports/.",
                "parameters_json_schema": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "Report title."},
                        "markdown_content": {"type": "string", "description": "Full Markdown report content."},
                        "filename": {"type": "string", "description": "Optional filename without directory."},
                    },
                    "required": ["title", "markdown_content"],
                },
            },
        ]
