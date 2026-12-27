"""Streamlit web interface for the AI Data Analyst Agent."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.agent import DataAnalystAgent
from src.config import get_settings
from src.data_loader import load_dataset
from src.tools import AnalystToolkit, SUPPORTED_AGGS, SUPPORTED_CHART_TYPES


st.set_page_config(
    page_title="AI Data Analyst Agent",
    page_icon="📊",
    layout="wide",
)

settings = get_settings()

st.title("📊 AI Data Analyst Agent")
st.caption(
    "Upload any tabular dataset and chat with a Gemini tool-calling analyst — "
    "with forecasting, anomaly detection, auto-insights, charts, and Markdown reports."
)

# ------------------------------------------------------------------
# Sidebar: Dataset & Agent Configuration
# ------------------------------------------------------------------
with st.sidebar:
    st.header("1. Dataset")
    uploaded = st.file_uploader(
        "Upload CSV, TSV, Excel, or JSON",
        type=["csv", "tsv", "xlsx", "xls", "json"],
    )
    use_sample = st.button("Use Sample Sales Dataset", width="stretch")

    st.divider()
    st.header("2. AI Agent Settings")
    mode = st.radio(
        "Execution Mode",
        options=["Gemini AI", "Offline Demo (No API Key)"],
        index=0 if settings.gemini_api_key else 1,
    )
    api_key_input = st.text_input(
        "Gemini API Key (optional override)",
        value="",
        type="password",
        placeholder="Using server key from .env / Secrets" if settings.gemini_api_key else "Paste Gemini API key...",
        help="Loaded automatically on the server from .env or Streamlit Secrets without exposing it to the browser. Never commit real keys to GitHub.",
        disabled=(mode != "Gemini AI"),
    )
    effective_api_key = api_key_input.strip() or settings.gemini_api_key
    model_options = [settings.gemini_model, "gemini-3.5-flash-lite", "gemini-2.5-flash"]
    model_options = list(dict.fromkeys(model_options))
    model_input = st.selectbox(
        "Gemini Model",
        options=model_options,
        index=0,
        disabled=(mode != "Gemini AI"),
    )

    if mode == "Gemini AI" and api_key_input.strip():
        st.success(f"Gemini AI ready (custom key, `{model_input}`)")
    elif mode == "Gemini AI" and settings.gemini_api_key:
        st.success(f"Gemini AI connected via server config (`{model_input}`)")
    elif mode == "Gemini AI":
        st.warning("No API key set — running in Offline Demo fallback.")
    else:
        st.info("Offline Demo mode active (local pandas/matplotlib tools).")

    st.divider()
    if st.button("Clear Chat History", width="stretch"):
        st.session_state["messages"] = []
        st.session_state["executive_brief"] = None
        if st.session_state.get("agent") is not None:
            st.session_state["agent"].reset_history()
        st.rerun()

# ------------------------------------------------------------------
# Session State & Dataset Loading
# ------------------------------------------------------------------
if "dataset_key" not in st.session_state:
    st.session_state["dataset_key"] = None
    st.session_state["df"] = None
    st.session_state["dataset_name"] = None
    st.session_state["messages"] = []
    st.session_state["executive_brief"] = None
    st.session_state["pending_prompt"] = None

if use_sample:
    df = load_dataset(settings.sample_data_path)
    st.session_state["df"] = df
    st.session_state["dataset_name"] = settings.sample_data_path.name
    st.session_state["dataset_key"] = "sample::" + settings.sample_data_path.name
    st.session_state["messages"] = []
    st.session_state["executive_brief"] = None
    st.session_state["agent"] = None
elif uploaded is not None:
    key = f"upload::{uploaded.name}::{uploaded.size}"
    if st.session_state["dataset_key"] != key:
        try:
            df = load_dataset(uploaded, filename=uploaded.name)
            st.session_state["df"] = df
            st.session_state["dataset_name"] = uploaded.name
            st.session_state["dataset_key"] = key
            st.session_state["messages"] = []
            st.session_state["executive_brief"] = None
            st.session_state["agent"] = None
        except Exception as exc:
            st.error(f"Could not load file: {exc}")

if st.session_state["df"] is None:
    st.info("Upload a dataset in the sidebar or click **Use Sample Sales Dataset** to get started.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]
dataset_name: str = st.session_state["dataset_name"]

# KPI strip
col1, col2, col3, col4 = st.columns(4)
total_cells = max(1, df.shape[0] * df.shape[1])
missing_pct = (df.isna().sum().sum() / total_cells) * 100
col1.metric("Dataset", dataset_name)
col2.metric("Rows", f"{df.shape[0]:,}")
col3.metric("Columns", f"{df.shape[1]}")
col4.metric("Missing Cells", f"{missing_pct:.2f}%")

# Build/refresh agent when config changes
agent_sig = (
    st.session_state["dataset_key"],
    mode,
    bool(effective_api_key),
    api_key_input.strip(),
    model_input.strip(),
)
if st.session_state.get("agent_sig") != agent_sig or st.session_state.get("agent") is None:
    toolkit = AnalystToolkit(
        df=df,
        dataset_name=dataset_name,
        charts_dir=settings.charts_dir,
        reports_dir=settings.reports_dir,
        max_result_chars=settings.max_result_chars,
    )
    offline_flag = (mode != "Gemini AI") or not effective_api_key
    st.session_state["agent"] = DataAnalystAgent(
        toolkit=toolkit,
        settings=settings,
        api_key=effective_api_key or None,
        model=model_input.strip() or settings.gemini_model,
        offline=offline_flag,
    )
    st.session_state["agent_sig"] = agent_sig

agent: DataAnalystAgent = st.session_state["agent"]
toolkit = agent.toolkit

# ------------------------------------------------------------------
# Main Workspace Tabs
# ------------------------------------------------------------------
tab_chat, tab_insights, tab_explore = st.tabs(
    ["💬 AI Chat Analyst", "📈 AI Brief & Quality", "🔍 Visual Explorer"]
)

# ================= TAB 1: AI CHAT =================
with tab_chat:
    st.markdown("**Smart Suggested Questions:**")
    suggestions = toolkit.suggest_questions(max_items=6)
    s_cols = st.columns(3)
    for idx, suggestion in enumerate(suggestions):
        if s_cols[idx % 3].button(suggestion, key=f"sugg_{idx}", width="stretch"):
            st.session_state["pending_prompt"] = suggestion

    st.divider()

    # Render conversation history
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            for chart_path in msg.get("charts", []):
                p = Path(chart_path)
                if p.is_file():
                    st.image(str(p), caption=p.name, width="stretch")
            for report_path in msg.get("reports", []):
                p = Path(report_path)
                if p.is_file():
                    st.download_button(
                        label=f"Download {p.name}",
                        data=p.read_text(encoding="utf-8"),
                        file_name=p.name,
                        mime="text/markdown",
                        key=f"dl_{msg['id']}_{p.name}",
                    )
            if msg.get("tool_trace"):
                with st.expander(f"Tool Call Trace ({len(msg['tool_trace'])} steps)", expanded=False):
                    st.json(msg["tool_trace"])

    chat_input_val = st.chat_input("Ask anything about your dataset...")
    pending = st.session_state.get("pending_prompt")
    st.session_state["pending_prompt"] = None
    user_prompt = chat_input_val or pending

    if user_prompt:
        msg_id = len(st.session_state["messages"])
        st.session_state["messages"].append({"id": msg_id, "role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner(f"Analyzing with {agent.mode_label}..."):
                resp = agent.ask(user_prompt)

            if resp.mode == "gemini_error":
                st.error(resp.answer)
            else:
                st.markdown(resp.answer)

            for chart_path in resp.charts:
                p = Path(chart_path)
                if p.is_file():
                    st.image(str(p), caption=p.name, width="stretch")
            for report_path in resp.reports:
                p = Path(report_path)
                if p.is_file():
                    st.download_button(
                        label=f"Download {p.name}",
                        data=p.read_text(encoding="utf-8"),
                        file_name=p.name,
                        mime="text/markdown",
                        key=f"dl_live_{msg_id}_{p.name}",
                    )
            if resp.tool_trace:
                with st.expander(f"Tool Call Trace ({len(resp.tool_trace)} steps)", expanded=False):
                    st.json(resp.tool_trace)

        st.session_state["messages"].append(
            {
                "id": msg_id + 1,
                "role": "assistant",
                "content": resp.answer,
                "charts": resp.charts,
                "reports": resp.reports,
                "tool_trace": resp.tool_trace,
            }
        )

# ================= TAB 2: AI BRIEF & QUALITY =================
with tab_insights:
    st.subheader("AI Executive Data Brief")
    if st.button("Generate AI Executive Brief", type="primary", key="btn_brief"):
        with st.spinner(f"Generating executive brief ({agent.mode_label})..."):
            st.session_state["executive_brief"] = agent.generate_executive_brief()

    brief_resp = st.session_state.get("executive_brief")
    if brief_resp is not None:
        if brief_resp.mode == "gemini_error":
            st.error(brief_resp.answer)
        else:
            st.markdown(brief_resp.answer)
            for chart_path in brief_resp.charts:
                p = Path(chart_path)
                if p.is_file():
                    st.image(str(p), caption=p.name, width="stretch")
            if brief_resp.tool_trace:
                with st.expander("Brief Tool Trace", expanded=False):
                    st.json(brief_resp.tool_trace)

    st.divider()
    st.subheader("Instant Data Quality Audit")
    quality = toolkit.check_data_quality()
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Quality Score", f"{quality['quality_score']}/100")
    q2.metric("Duplicate Rows", f"{quality['duplicate_rows']}")
    q3.metric("Cols w/ Missing", f"{len(quality['missing_values'])}")
    q4.metric("Cols w/ Outliers", f"{len(quality['iqr_outliers'])}")

    if quality["missing_values"]:
        st.markdown("**Missing Values**")
        st.dataframe(pd.DataFrame(quality["missing_values"]).T, width="stretch")
    if quality["iqr_outliers"]:
        st.markdown("**IQR Outliers Summary**")
        st.dataframe(pd.DataFrame(quality["iqr_outliers"]).T, width="stretch")

    stats = toolkit.get_summary_statistics()
    if stats["numeric"]:
        st.markdown("**Numeric Summary Statistics**")
        st.dataframe(pd.DataFrame(stats["numeric"]).T, width="stretch")

# ================= TAB 3: VISUAL EXPLORER =================
with tab_explore:
    st.subheader("Interactive Chart Builder")
    all_cols = list(df.columns)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    c_type, c_x, c_y, c_hue, c_agg = st.columns(5)
    chart_type = c_type.selectbox("Chart Type", options=sorted(SUPPORTED_CHART_TYPES), index=0)
    x_col = c_x.selectbox("X Column", options=["(None)"] + all_cols, index=1 if all_cols else 0)
    y_col = c_y.selectbox(
        "Y Column",
        options=["(None)"] + all_cols,
        index=(all_cols.index(num_cols[0]) + 1) if num_cols else 0,
    )
    hue_col = c_hue.selectbox("Group / Hue", options=["(None)"] + all_cols, index=0)
    agg_options = sorted(SUPPORTED_AGGS)
    agg_mode = c_agg.selectbox("Aggregation", options=agg_options, index=agg_options.index("sum"))

    if st.button("Render Chart", key="btn_render_chart"):
        res = toolkit.create_chart(
            chart_type=chart_type,
            title=f"{chart_type.title()} Chart — {dataset_name}",
            x=None if x_col == "(None)" else x_col,
            y=None if y_col == "(None)" else y_col,
            hue=None if hue_col == "(None)" else hue_col,
            agg=agg_mode,
            filename="explorer_chart.png",
        )
        if res.get("ok"):
            st.image(res["chart_path"], caption=res["title"], width="stretch")
        else:
            st.error(res.get("error", "Could not generate chart."))

    st.divider()
    st.subheader("Data Preview & Schema")
    st.dataframe(df.head(50), width="stretch")
    schema_df = (
        df.dtypes.astype(str)
        .to_frame("dtype")
        .assign(missing=df.isna().sum(), unique=df.nunique(dropna=True))
    )
    st.dataframe(schema_df, width="stretch")
