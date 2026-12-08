"""LangChain tool-agent.

Registers classified tools (ingestion / EDA / feature stats) as LangChain
tools and runs a ReAct agent (`create_react_agent`) that the LLM can call.
Raw rows are NEVER exposed; every tool returns compact, row-free summaries.

Graceful fallback: when no OPENROUTER_API_KEY is set (or any error occurs),
a deterministic EDA summary is returned, plus the list of available tools.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from langchain_core.tools import tool

from tools.eda import EDATools
from data_ingestion.loader import DatasetInfo


# ---------------------------------------------------------------------------
# Server-side context (dataframe never returned to the LLM)
# ---------------------------------------------------------------------------
_ctx: Dict[str, Any] = {"df": None, "info": None}


def _df() -> pd.DataFrame:
    df = _ctx.get("df")
    if df is None:
        raise RuntimeError("No dataset loaded")
    return df


# ---------------------------------------------------------------------------
# LangChain tools — return compact metadata only
# ---------------------------------------------------------------------------
@tool
def get_columns() -> List[Dict[str, str]]:
    """Return column names + dtypes for the current dataset (no raw rows)."""
    df = _df()
    return [{"column": c, "dtype": str(df[c].dtype)} for c in df.columns]


@tool
def get_missing_counts() -> Dict[str, int]:
    """Missing value counts per column."""
    df = _df()
    return {c: int(df[c].isna().sum()) for c in df.columns}


@tool
def get_column_stats(column: str) -> Dict[str, Any]:
    """Return statistical profile for one column (no raw values)."""
    df = _df()
    if column not in df.columns:
        return {"error": f"unknown column: {column}"}
    profile = EDATools.column_profile(df)
    return profile.get(column, {})


@tool
def correlation_matrix() -> Dict[str, Any]:
    """Pearson correlation for numeric columns."""
    df = _df()
    numeric = df.select_dtypes(include=[np.number])
    if len(numeric.columns) < 2:
        return {"columns": [], "matrix": []}
    return EDATools.correlation_matrix(numeric)


@tool
def missing_summary() -> Dict[str, Any]:
    """Columns with missing values + counts + percentages."""
    return EDATools.missing_summary(_df())


@tool
def cardinality_report(max_cardinality: int = 50) -> Dict[str, Any]:
    """High-cardinality categorical column report."""
    return EDATools.cardinality_report(_df(), max_cardinality=max_cardinality)


@tool
def numeric_vs_categorical() -> Dict[str, List[str]]:
    """Split columns into numeric vs categorical."""
    df = _df()
    numeric, categorical = [], []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col].dtype):
            numeric.append(col)
        else:
            categorical.append(col)
    return {"numeric_columns": numeric, "categorical_columns": categorical}


@tool
def value_counts(column: str, top_n: int = 10) -> Dict[str, int]:
    """Top-N value counts for a categorical column (frequencies, no raw dump)."""
    df = _df()
    if column not in df.columns:
        return {"error": f"unknown column: {column}"}
    vc = df[column].value_counts(dropna=False).head(top_n)
    return {str(k): int(v) for k, v in vc.items()}


@tool
def shape() -> Dict[str, int]:
    """Number of rows and columns."""
    df = _df()
    return {"n_rows": int(df.shape[0]), "n_columns": int(df.shape[1])}


LANGCHAIN_TOOLS = [
    get_columns,
    get_missing_counts,
    get_column_stats,
    correlation_matrix,
    missing_summary,
    cardinality_report,
    numeric_vs_categorical,
    value_counts,
    shape,
]


def list_langchain_tools() -> List[Dict[str, str]]:
    """Enumerate tools registered with the LangChain agent."""
    out = []
    for t in LANGCHAIN_TOOLS:
        out.append({
            "name": t.name,
            "description": (t.description or "").strip().split("\n")[0],
            "args": json.dumps(getattr(t, "args", {})),
        })
    return out


# ---------------------------------------------------------------------------
# ReAct agent
# ---------------------------------------------------------------------------
EDA_TOOL_PROMPT = """You are a data-science EDA agent. You can call tools to
inspect a dataset. You NEVER see raw rows — only column names, dtypes,
statistics, correlations, missing counts, cardinality, frequencies.

Task: explore the dataset. Identify:
- which columns are likely useful features vs identifiers/noise
- high-missing or high-cardinality columns to drop
- numeric vs categorical
- notable correlations
- suggested target column if any (label/anomaly/class/target)

Return concise findings. Do not output raw data."""


def _llm_model():
    """OpenRouter via LangChain ChatOpenAI (OpenAI-compatible)."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY"),
        model=os.environ.get("OPENROUTER_MODEL", "openrouter/auto"),
        temperature=0.2,
        max_tokens=1500,
    )


def build_eda_agent():
    """Construct LangChain ReAct agent bound to LANGCHAIN_TOOLS."""
    from langgraph.prebuilt import create_react_agent

    return create_react_agent(_llm_model(), LANGCHAIN_TOOLS, prompt=EDA_TOOL_PROMPT)


def _deterministic_findings() -> Dict[str, Any]:
    """No-LLM fallback EDA summary + tools list."""
    df = _df()
    numeric, categorical = [], []
    for col in df.columns:
        (numeric if pd.api.types.is_numeric_dtype(df[col].dtype) else categorical).append(col)
    missing = {c: int(df[c].isna().sum()) for c in df.columns}
    return {
        "llm_used": False,
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "missing_counts": missing,
        "column_profile": EDATools.column_profile(df),
        "correlation": correlation_matrix.invoke({}),
        "cardinality": cardinality_report.invoke({}),
        "note": "Set OPENROUTER_API_KEY to enable LLM ReAct agent.",
    }


def run_eda_tool_agent(
    df: pd.DataFrame,
    info: Optional[DatasetInfo] = None,
    query: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the LangChain EDA tool agent; always returns compact metadata."""
    _ctx["df"] = df
    _ctx["info"] = info
    query = query or "Explore this dataset and summarize findings for anomaly detection."

    tools_available = list_langchain_tools()

    if not os.environ.get("OPENROUTER_API_KEY"):
        findings = _deterministic_findings()
        findings["tools_available"] = tools_available
        return findings

    try:
        agent = build_eda_agent()
        column_names = list(df.columns)
        msg = f"{query}\n\nColumns: {json.dumps(column_names)}\nShape: {df.shape}"
        resp = agent.invoke({"messages": [{"role": "user", "content": msg}]})

        messages = resp.get("messages", [])
        tool_calls_made: List[Dict[str, Any]] = []
        final_text = ""
        for m in messages:
            tc = getattr(m, "tool_calls", None)
            if tc:
                for call in tc:
                    tool_calls_made.append({
                        "name": call.get("name"),
                        "args": call.get("args"),
                    })
            content = getattr(m, "content", None)
            if content:
                final_text = content if isinstance(content, str) else str(content)

        return {
            "llm_used": True,
            "findings": final_text,
            "tool_calls_made": tool_calls_made,
            "n_tool_calls": len(tool_calls_made),
            "tools_available": tools_available,
        }
    except Exception as exc:  # noqa: BLE001
        findings = _deterministic_findings()
        findings["llm_used"] = False
        findings["error"] = str(exc)
        findings["tools_available"] = tools_available
        return findings
