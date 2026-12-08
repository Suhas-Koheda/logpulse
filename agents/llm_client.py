"""LLM client for OpenRouter free models.

Used by LangGraph agents to reason over column names and statistics.
Falls back to deterministic heuristics if no API key is configured.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import requests

from config.settings import API_HOST  # noqa: F401  (kept for parity)


class OpenRouterLLM:
    """Thin wrapper over OpenRouter chat completions.

    Set OPENROUTER_API_KEY in environment to enable LLM reasoning.
    Otherwise all methods return a deterministic fallback.
    """

    def __init__(
        self,
        model: str = "openrouter/auto",
        temperature: float = 0.2,
        max_tokens: int = 1000,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.base_url = "https://openrouter.ai/api/v1"

    def available(self) -> bool:
        return bool(self.api_key)

    def chat(
        self,
        messages: List[Dict[str, str]],
        response_format: Optional[Dict[str, str]] = None,
    ) -> str:
        """Send a chat completion request. Returns raw text content."""
        if not self.available():
            return json.dumps({"fallback": True, "reason": "no_api_key"})

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if response_format:
            payload["response_format"] = response_format

        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"fallback": True, "reason": str(exc)})

    def reason_over_columns(
        self,
        columns: List[str],
        dtypes: Dict[str, str],
        missing: Dict[str, int],
        task: str = "eda",
    ) -> Dict[str, Any]:
        """Ask the LLM to reason about columns (never raw rows)."""
        prompt = f"""
You are a data-science agent analyzing log-dataset metadata. You ONLY see
column names, dtypes, and missing counts — NEVER raw rows.

Dataset columns: {json.dumps(columns)}
Dtypes: {json.dumps(dtypes)}
Missing counts: {json.dumps(missing)}

Task: {task}

Return a JSON object with your analysis. Do not include raw data.
"""
        content = self.chat(
            [
                {"role": "system", "content": "You are a careful data-science agent. Output valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
        )
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {"fallback": True, "raw": content}


# Singleton instance
llm = OpenRouterLLM()
