"""LLM transport adapters. No backend has arbitrary code-execution privileges."""

from __future__ import annotations

import json
import os
from typing import Any, Protocol


class Backend(Protocol):
    demo_mode: bool

    def respond(self, role: str, instructions: str, payload: dict[str, Any]) -> dict[str, Any]: ...


def parse_json_response(content: str) -> dict[str, Any]:
    """Parse an LLM response; reject non-object results rather than evaluating text."""
    try:
        response = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned invalid JSON: {content[:250]}") from exc
    if not isinstance(response, dict):
        raise ValueError("LLM must return one JSON object")
    return response


class OpenAIBackend:
    """OpenAI-compatible chat completions interface (requires `pip install -e '.[llm]'`).

    Only a textual note and compact cluster summaries reach the provider, not the
    raw count matrix. Review sample identifiers and the note for sensitive data.
    """

    demo_mode = False

    def __init__(self, model: str = "gpt-4.1-mini", api_key: str | None = None,
                 base_url: str | None = None):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the LLM extra: pip install -e '.[llm]'") from exc
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("Set OPENAI_API_KEY or pass api_key= for live annotation")
        kwargs = {"api_key": key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.model = model

    def respond(self, role: str, instructions: str, payload: dict[str, Any]) -> dict[str, Any]:
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": instructions + "\nReturn valid JSON only."},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False, allow_nan=False)},
            ],
            response_format={"type": "json_object"},
        )
        content = completion.choices[0].message.content
        if not content:
            raise ValueError(f"Empty response from LLM for role={role}")
        return parse_json_response(content)


class DemoBackend:
    """Fully OFFLINE scripted fake answers for testing the wiring, NOT cell typing.

    The labels and supporting genes are manufactured for illustration. Never use
    DemoBackend outputs as biological annotations or benchmarking predictions.
    """

    demo_mode = True

    def respond(self, role: str, instructions: str, payload: dict[str, Any]) -> dict[str, Any]:
        if role == "receiver":
            return {"species": "", "tissue": "", "disease": "", "batch_key": None,
                    "batch_mode": "", "allowed_labels": None}
        if role in {"annotator", "evaluator_blind", "adjudicator"}:
            allowed = payload.get("allowed_labels") or ["Unassigned"]
            annotations = []
            for i, cluster in enumerate(payload["clusters"]):
                markers = [m["gene"] for m in cluster.get("markers", [])[:3]]
                annotations.append({
                    "cluster_id": str(cluster["cluster_id"]),
                    "label": allowed[i % len(allowed)],
                    "subtype": None, "state": None,
                    "supporting_genes": markers, "contradicting_genes": [],
                    "alternatives": [], "confidence": "low",
                    "rationale": "SCRIPTED DEMO PLACEHOLDER: not a biological inference.",
                })
            return {"annotations": annotations}
        if role == "evaluator":
            if payload["round_index"] == 0:
                return {"action": "reannotate", "reason": "Demo of feedback loop; no real critique",
                        "target_clusters": [], "issues": ["Demo backend has no biological validity"]}
            return {"action": "finish", "reason": "Demo iteration complete (not scientifically validated)",
                    "issues": ["All labels were manufactured by DemoBackend"]}
        raise ValueError(f"Unknown agent role: {role}")

