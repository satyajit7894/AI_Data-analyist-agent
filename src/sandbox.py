"""Restricted AST-validated execution sandbox for pandas analysis snippets.

Note: This protects against accidental destructive calls and common escape
patterns during local interactive analysis. It is not a substitute for an
OS-level container when executing untrusted code in multi-tenant production.
"""

from __future__ import annotations

import ast
import contextlib
import io
from typing import Any

import numpy as np
import pandas as pd


BLOCKED_NAMES = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "object",
        "type",
        "super",
        "memoryview",
        "classmethod",
        "staticmethod",
        "property",
        "os",
        "sys",
        "subprocess",
        "shutil",
        "pathlib",
        "socket",
        "urllib",
        "requests",
    }
)

BLOCKED_NODE_TYPES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.Raise,
    ast.Delete,
)

SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "print": print,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def validate_code(code: str) -> ast.Module:
    """Parse and validate code against disallowed AST nodes, names, and attributes."""
    if not code or not code.strip():
        raise ValueError("Code snippet is empty.")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"Syntax error in code: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, BLOCKED_NODE_TYPES):
            raise ValueError(f"Disallowed Python construct: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            raise ValueError(f"Disallowed name: '{node.id}'")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"Disallowed private/dunder attribute: '{node.attr}'")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"Disallowed dunder name: '{node.id}'")

    return tree


def _format_value(value: Any, max_chars: int) -> str:
    """Format a Python/pandas result cleanly for LLM and CLI consumption."""
    if value is None:
        return ""
    if isinstance(value, pd.DataFrame):
        if value.empty:
            return "Empty DataFrame"
        text = value.head(40).to_string()
        if len(value) > 40:
            text += f"\n... ({len(value)} total rows shown: first 40)"
    elif isinstance(value, pd.Series):
        if value.empty:
            return "Empty Series"
        text = value.head(40).to_string()
        if len(value) > 40:
            text += f"\n... ({len(value)} total entries shown: first 40)"
    elif isinstance(value, float):
        text = f"{value:,.4f}"
    else:
        text = str(value)

    if len(text) > max_chars:
        text = text[:max_chars] + "\n... [output truncated]"
    return text


def execute_pandas_code(code: str, df: pd.DataFrame, max_chars: int = 8000) -> dict[str, Any]:
    """Execute a validated pandas snippet against a copy of df."""
    tree = validate_code(code)

    env: dict[str, Any] = {
        "__builtins__": SAFE_BUILTINS,
        "df": df.copy(),
        "pd": pd,
        "np": np,
    }

    stdout_buf = io.StringIO()
    last_expr_value: Any = None

    with contextlib.redirect_stdout(stdout_buf):
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            exec_body = ast.Module(body=tree.body[:-1], type_ignores=[])
            last_expr = ast.Expression(body=tree.body[-1].value)
            if exec_body.body:
                exec(compile(exec_body, "<analyst_query>", "exec"), env)  # noqa: S102
            last_expr_value = eval(compile(last_expr, "<analyst_query>", "eval"), env)  # noqa: S307
        else:
            exec(compile(tree, "<analyst_query>", "exec"), env)  # noqa: S102

    result_obj = env.get("result", last_expr_value)
    stdout_text = stdout_buf.getvalue().strip()
    result_text = _format_value(result_obj, max_chars)

    parts = []
    if stdout_text:
        parts.append(stdout_text)
    if result_text and result_text != stdout_text:
        parts.append(result_text)

    combined = "\n\n".join(parts).strip() or "Code executed successfully with no output."
    if len(combined) > max_chars:
        combined = combined[:max_chars] + "\n... [output truncated]"

    return {"ok": True, "output": combined}
