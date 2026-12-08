"""LangGraph multi-agent pipeline for LogPulse.

Agent-driven flow:
  profile -> ingest(agent-chosen loader) -> eda -> feature_selection -> training -> inference

The agent profiles each file (extension, header, sample lines) and decides
which loader to use. Raw rows never leave the server.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import StateGraph, END

from data_ingestion.loader import DataIngestion, DatasetInfo, FileProfiler, DynamicLoader
from tools.ingestion import FileProfile
from agents.eda_agent import EDAAgent
from agents.tool_agent import run_eda_tool_agent, list_langchain_tools
from agents.feature_selection_agent import FeatureSelectionAgent
from agents.training_agent import TrainingAgent
from agents.inference_agent import InferenceAgent
from agents.llm_client import llm


# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
class PipelineState(TypedDict, total=False):
    # Input
    source: str
    file_path: str
    target_column: Optional[str]
    force_retrain: bool
    loader: Optional[str]           # agent-chosen loader
    model_type: str = "auto"        # agent-chosen model (auto -> pick from EDA)

    # Profiling (agent inspects file before loading)
    file_profile: Optional[FileProfile]

    # Dataset metadata (row-free)
    dataset_info: Optional[DatasetInfo]
    df: Any  # pandas DataFrame (server-side only)

    # Tool-agent (LangChain ReAct over classified tools)
    tool_agent_findings: Optional[Dict[str, Any]]

    # EDA
    eda_report: Optional[Dict[str, Any]]

    # Feature selection
    selection_report: Optional[Dict[str, Any]]

    # Training
    training_report: Optional[Dict[str, Any]]
    model_path: Optional[str]
    model_fingerprint: Optional[str]

    # Inference
    inference_result: Optional[Dict[str, Any]]
    query_row_index: Optional[int]

    # Control
    current_step: str
    error: Optional[str]
    cache_hit: bool


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def profile_node(state: PipelineState) -> PipelineState:
    """Agent profiles the file to decide how to load it."""
    ingestion = DataIngestion()
    profile = ingestion.profile_file(state["file_path"])

    # Let the LLM agent choose the loader based on the profile (no raw rows seen)
    loader_choice = _agent_choose_loader(profile)

    return {
        **state,
        "file_profile": profile,
        "loader": loader_choice,
        "current_step": "profiled",
    }


def _agent_choose_loader(profile: FileProfile) -> str:
    """Ask the LLM which loader to use, based on file profile only."""
    prompt = f"""
You are a data-engineering agent. You only see a file profile (never raw rows).

File profile:
- path: {profile.path}
- extension: {profile.extension}
- size_bytes: {profile.size_bytes}
- first_line: {profile.first_line}
- sample_lines: {json.dumps(profile.sample_lines)}
- detected_delimiter: {profile.detected_delimiter}
- looks_like_jsonl: {profile.looks_like_jsonl}
- looks_like_parquet: {profile.looks_like_parquet}
- looks_like_raw_log: {profile.looks_like_raw_log}

Available loaders: parquet, csv, jsonl, raw_log

Choose the best loader and reply with JSON: {{"loader": "<loader>"}}.
"""
    content = llm.chat(
        [
            {"role": "system", "content": "You choose a file loader based on metadata only. Output valid JSON."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
    )
    try:
        result = json.loads(content)
        loader = result.get("loader", profile.suggested_loader)
        if loader not in ("parquet", "csv", "jsonl", "raw_log"):
            loader = profile.suggested_loader
        return loader
    except Exception:
        return profile.suggested_loader


def ingest_node(state: PipelineState) -> PipelineState:
    """Ingest dataset using the agent-chosen loader."""
    ingestion = DataIngestion()
    source = state["source"]
    file_path = state["file_path"]
    loader = state.get("loader")

    info = ingestion.ingest(source, file_path, loader=loader)
    df = ingestion.get_dataframe(source, info.file_hash)

    # Target column: explicit input > agent hint from profiling
    target_column = state.get("target_column") or info.target_column

    return {
        **state,
        "dataset_info": info,
        "df": df,
        "target_column": target_column,
        "current_step": "ingested",
        "cache_hit": False,
    }



def tool_agent_node(state: PipelineState) -> PipelineState:
    """LangChain tool agent: run classified tools to explore dataset (metadata only)."""
    df = state["df"]
    info = state["dataset_info"]

    findings = run_eda_tool_agent(
        df=df,
        info=info,
        query="Explore dataset for anomaly detection. Which columns are useful "
              "features vs identifiers/noise? High-missing or high-cardinality? "
              "Numeric vs categorical? Correlations? Suggested target column?",
    )

    return {
        **state,
        "tool_agent_findings": findings,
        "current_step": "tool_agent_complete",
    }


def eda_node(state: PipelineState) -> PipelineState:
    """EDA node: run EDA tool + LLM reasoning over column names only."""
    df = state["df"]
    info = state["dataset_info"]

    agent = EDAAgent()
    eda_report = agent.run(df, info)

    llm_reasoning = llm.reason_over_columns(
        columns=info.columns,
        dtypes=info.dtypes,
        missing=info.missing_counts,
        task="identify which columns are likely useful features vs identifiers/noise for anomaly detection",
    )
    eda_report["llm_reasoning"] = llm_reasoning
    if state.get("tool_agent_findings"):
        eda_report["tool_agent_findings"] = state["tool_agent_findings"]
        eda_report["langchain_tools_available"] = state["tool_agent_findings"].get("tools_available", [])

    return {
        **state,
        "eda_report": eda_report,
        "current_step": "eda_complete",
    }


def feature_selection_node(state: PipelineState) -> PipelineState:
    """Feature selection node: pick features based on EDA + config."""
    df = state["df"]
    info = state["dataset_info"]
    eda_report = state["eda_report"]
    target = state["target_column"]

    agent = FeatureSelectionAgent()
    selection_report = agent.run(
        eda_report=eda_report,
        dataset_info=info,
        target_column=target,
        df=df,
        k=10,
    )

    return {
        **state,
        "selection_report": selection_report,
        "current_step": "features_selected",
    }


def training_node(state: PipelineState) -> PipelineState:
    """Training node: train LightGBM or retrieve cached model."""
    df = state["df"]
    selection_report = state["selection_report"]
    info = state["dataset_info"]
    force_retrain = state.get("force_retrain", False)
    model_type = state.get("model_type", "auto")
    eda_report = state.get("eda_report")

    agent = TrainingAgent()
    training_report = agent.run(
        df=df,
        selection_report=selection_report,
        dataset_info=info,
        force_retrain=force_retrain,
        model_type=model_type,
        eda_report=eda_report,
    )

    return {
        **state,
        "training_report": training_report,
        "model_path": training_report["model_path"],
        "model_fingerprint": training_report.get("fingerprint"),
        "cache_hit": training_report.get("cache_hit", False),
        "current_step": "trained",
    }


def inference_node(state: PipelineState) -> PipelineState:
    """Inference node: score anomalies + explain a row."""
    model_path = state["model_path"]
    df = state["df"]
    selection_report = state["selection_report"]
    row_index = state.get("query_row_index")

    agent = InferenceAgent()
    result = agent.run(
        model_path=model_path,
        df=df,
        feature_names=selection_report["selected_features"],
        row_index=row_index,
        top_k=5,
    )

    return {
        **state,
        "inference_result": result,
        "current_step": "inference_complete",
    }


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------
def build_pipeline_graph() -> StateGraph:
    builder = StateGraph(PipelineState)

    builder.add_node("profile", profile_node)
    builder.add_node("ingest", ingest_node)
    builder.add_node("tool_agent", tool_agent_node)
    builder.add_node("eda", eda_node)
    builder.add_node("feature_selection", feature_selection_node)
    builder.add_node("training", training_node)
    builder.add_node("inference", inference_node)

    builder.set_entry_point("profile")
    builder.add_edge("profile", "ingest")
    builder.add_edge("ingest", "tool_agent")
    builder.add_edge("tool_agent", "eda")
    builder.add_edge("eda", "feature_selection")
    builder.add_edge("feature_selection", "training")
    builder.add_edge("training", "inference")
    builder.add_edge("inference", END)

    return builder.compile()


# ---------------------------------------------------------------------------
# Convenience runner
# ---------------------------------------------------------------------------
def run_full_pipeline(
    source: str,
    file_path: str,
    target_column: Optional[str] = None,
    force_retrain: bool = False,
    query_row_index: Optional[int] = None,
    loader: Optional[str] = None,
    model_type: str = "auto",
) -> Dict[str, Any]:
    """Run the complete LangGraph pipeline end-to-end."""
    graph = build_pipeline_graph()
    initial_state: PipelineState = {
        "source": source,
        "file_path": file_path,
        "target_column": target_column,
        "force_retrain": force_retrain,
        "query_row_index": query_row_index,
        "loader": loader,
        "model_type": model_type,
        "current_step": "start",
    }
    final_state = graph.invoke(initial_state)  # type: ignore[arg-type]

    di = final_state.get("dataset_info")
    return {
        "dataset": di.name if di else None,
        "source": source,
        "file_hash": di.file_hash if di else None,
        "loader_used": di.loader_used if di else None,
        "target_column": di.target_column if di else None,
        "eda": final_state.get("eda_report"),
        "feature_selection": final_state.get("selection_report"),
        "training": final_state.get("training_report"),
        "inference": final_state.get("inference_result"),
        "cache_hit": final_state.get("cache_hit", False),
        "current_step": final_state.get("current_step"),
        "error": final_state.get("error"),
    }
