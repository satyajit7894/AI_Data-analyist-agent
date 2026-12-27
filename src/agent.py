"""Core AI Data Analyst Agent powered by Gemini function calling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .config import Settings, get_settings
from .offline_analyst import run_offline_analysis
from .tools import AnalystToolkit


SYSTEM_PROMPT_TEMPLATE = """You are a senior AI Data Analyst Agent. You analyze tabular datasets accurately using your tools and communicate crisp, decision-ready insights.

Current dataset schema:
{schema}

Guidelines:
1. ALWAYS verify numbers with tools (`run_pandas_query`, `get_summary_statistics`, `check_data_quality`) before citing them. Never guess or fabricate metrics.
2. When comparing groups, tracking trends over time, inspecting distributions, or checking correlations, proactively call `create_chart` to save a clear visual.
3. For broad requests like "explore this dataset" or "give me a full report", inspect overview, summary stats, data quality, key drivers, create 2-3 insightful charts, and save a structured report using `save_insight_report`.
4. Note any data-quality caveats (missing values, duplicates, outliers) that could affect conclusions.
5. Present answers with concise Markdown sections, exact numbers, key takeaways, and 2-4 concrete recommendations.
"""


@dataclass
class AgentResponse:
    """Structured response returned for each analyst turn."""

    answer: str
    charts: list[str] = field(default_factory=list)
    reports: list[str] = field(default_factory=list)
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    mode: str = "gemini"


class DataAnalystAgent:
    """Stateful conversational data analyst with tool-calling support."""

    def __init__(
        self,
        toolkit: AnalystToolkit,
        settings: Settings | None = None,
        api_key: str | None = None,
        model: str | None = None,
        offline: bool = False,
        on_tool_call: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.toolkit = toolkit
        self.settings = settings or get_settings()
        self.api_key = (api_key or self.settings.gemini_api_key or "").strip() or None
        self.model = (model or self.settings.gemini_model).strip()
        self.offline = offline or (self.api_key is None)
        self.on_tool_call = on_tool_call
        self._history: list[Any] = []
        self._client: Any = None
        self._types: Any = None

        if not self.offline:
            self._init_gemini_client()

    def _init_gemini_client(self) -> None:
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=self.api_key)
        self._types = types

    @property
    def mode_label(self) -> str:
        return "offline" if self.offline else f"gemini ({self.model})"

    def reset_history(self) -> None:
        """Clear conversation memory while keeping the loaded dataset."""
        self._history.clear()

    def _build_system_instruction(self) -> str:
        return SYSTEM_PROMPT_TEMPLATE.format(schema=self.toolkit.get_schema_summary())

    def ask(self, question: str) -> AgentResponse:
        """Answer a natural-language question about the loaded dataset."""
        cleaned = (question or "").strip()
        if not cleaned:
            return AgentResponse(answer="Please enter a question about your dataset.", mode="offline" if self.offline else "gemini")

        self.toolkit.reset_turn_artifacts()

        if self.offline:
            answer, trace = run_offline_analysis(self.toolkit, cleaned)
            charts, reports = self.toolkit.get_turn_artifacts()
            return AgentResponse(
                answer=answer,
                charts=charts,
                reports=reports,
                tool_trace=trace,
                mode="offline",
            )

        return self._ask_gemini(cleaned)

    def _ask_gemini(self, question: str) -> AgentResponse:
        types = self._types
        declarations = [
            types.FunctionDeclaration(**decl)
            for decl in self.toolkit.get_function_declarations()
        ]
        tool = types.Tool(function_declarations=declarations)
        config = types.GenerateContentConfig(
            system_instruction=self._build_system_instruction(),
            tools=[tool],
            temperature=0.1,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

        # Append the new user turn to persistent conversation history.
        contents = list(self._history)
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))

        trace: list[dict[str, Any]] = []
        final_text = ""

        try:
            for _step in range(self.settings.max_tool_steps):
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )

                candidates = getattr(response, "candidates", None) or []
                if not candidates or not candidates[0].content:
                    final_text = "No response content returned by the model."
                    break

                model_content = candidates[0].content
                contents.append(model_content)

                function_calls = []
                text_chunks = []
                for part in model_content.parts or []:
                    fc = getattr(part, "function_call", None)
                    if fc is not None:
                        function_calls.append(fc)
                    elif getattr(part, "text", None):
                        text_chunks.append(part.text)

                if not function_calls:
                    final_text = "\n".join(text_chunks).strip()
                    break

                response_parts = []
                for fc in function_calls:
                    tool_name = fc.name
                    tool_args = dict(fc.args) if fc.args else {}
                    if self.on_tool_call:
                        self.on_tool_call(tool_name, tool_args)

                    result = self.toolkit.dispatch(tool_name, tool_args)
                    trace.append(
                        {
                            "tool": tool_name,
                            "args": tool_args,
                            "ok": bool(result.get("ok", False)),
                        }
                    )
                    response_parts.append(
                        types.Part.from_function_response(
                            name=tool_name,
                            response=result,
                        )
                    )

                contents.append(types.Content(role="user", parts=response_parts))
            else:
                final_text = (
                    "Reached the maximum number of tool-calling steps before finalizing. "
                    "Please narrow your question or increase `MAX_TOOL_STEPS`."
                )
        except Exception as exc:
            msg = str(exc)
            hint = ""
            if "404" in msg or "NOT_FOUND" in msg:
                hint = "\n\n_Tip: Switch the model to `gemini-3.5-flash-lite` in the sidebar or `.env`._"
            elif "401" in msg or "403" in msg or "API_KEY" in msg.upper():
                hint = "\n\n_Tip: Verify your `GEMINI_API_KEY` or switch to Offline Demo mode._"
            elif "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                hint = "\n\n_Tip: Rate limit reached — wait a moment or try Offline Demo mode._"
            return AgentResponse(
                answer=f"**Gemini API Error ({type(exc).__name__}):** {msg[:400]}{hint}",
                charts=self.toolkit.get_turn_artifacts()[0],
                reports=self.toolkit.get_turn_artifacts()[1],
                tool_trace=trace,
                mode="gemini_error",
            )

        self._history = contents
        charts, reports = self.toolkit.get_turn_artifacts()
        return AgentResponse(
            answer=final_text or "Analysis complete.",
            charts=charts,
            reports=reports,
            tool_trace=trace,
            mode="gemini",
        )

    def generate_executive_brief(self) -> AgentResponse:
        """Generate a concise executive AI brief covering KPIs, anomalies, trends, and actions."""
        prompt = (
            "Generate a concise Executive Data Brief for this dataset. "
            "Use your tools to inspect overview, summary statistics, data quality, and detect anomalies "
            "on the primary numeric metric. Summarize: (1) Key KPIs, (2) Standout segments or trends, "
            "(3) Data quality caveats & anomalies, and (4) 3 concrete recommendations. "
            "Keep it crisp and decision-ready."
        )
        return self.ask(prompt)
