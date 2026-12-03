"""Real, locally hosted LLM backend for LANTHIA; no API key or cloud calls.

This adapter belongs to the optional demo_free folder, leaving LANTHIA's
published backend choices and core package unchanged.
"""

from __future__ import annotations

import json
from typing import Any
from copy import deepcopy
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from lanthia.backends import parse_json_response


_STR = {"type": "string"}
_STR_OR_NULL = {"type": ["string", "null"]}
_STR_ARRAY = {"type": "array", "items": _STR}
_LABELS_OR_NULL = {"type": ["array", "null"], "items": _STR}

# Ollama supports JSON-schema-constrained output. Schemas are *transport*
# safeguards; LANTHIA still validates labels, actions, and measured genes.
_OUTPUT_SCHEMAS: dict[str, dict[str, Any]] = {
    "receiver": {
        "type": "object",
        "properties": {
            "species": _STR, "tissue": _STR, "disease": _STR,
            "batch_key": _STR_OR_NULL,
            "batch_mode": {"type": "string", "enum": ["none", "review", "harmony"]},
            "allowed_labels": _LABELS_OR_NULL,
        },
        "required": ["species", "tissue", "disease", "batch_key", "batch_mode", "allowed_labels"],
    },
    "annotator": {
        "type": "object",
        "properties": {
            "annotations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "cluster_id": _STR, "lineage": _STR, "label": _STR,
                        "subtype": _STR_OR_NULL, "state": _STR_OR_NULL,
                        "supporting_genes": _STR_ARRAY,
                        "contradicting_genes": _STR_ARRAY,
                        "alternatives": _STR_ARRAY,
                        "rationale": _STR,
                        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                    },
                    "required": ["cluster_id", "label", "supporting_genes", "rationale",
                                 "confidence"],
                },
            },
        },
        "required": ["annotations"],
    },
    "evaluator": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["finish", "reannotate",
                                                       "recluster", "integrate_batch"]},
            "reason": _STR,
            "issues": _STR_ARRAY,
            "target_clusters": _STR_ARRAY,
            "suggested_resolution": {"type": ["number", "null"]},
        },
        "required": ["action", "reason", "issues", "target_clusters",
                     "suggested_resolution"],
    },
}
_OUTPUT_SCHEMAS["evaluator_blind"] = _OUTPUT_SCHEMAS["annotator"]
_OUTPUT_SCHEMAS["adjudicator"] = _OUTPUT_SCHEMAS["annotator"]
_OUTPUT_SCHEMAS["hypothesis"] = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "verdict": {"type": "string", "enum": ["strong", "partial", "weak", "contradicted"]},
        "supporting_genes": {"type": "array", "maxItems": 6, "items": _STR},
        "conflicting_genes": {"type": "array", "maxItems": 6, "items": _STR},
        "tests": {"type": "array", "maxItems": 4, "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"gene": {"type": "string", "maxLength": 64},
                           "direction": {"type": "string", "enum": ["enriched", "depleted"]}},
            "required": ["gene", "direction"]}},
        "rationale": {"type": "string", "maxLength": 300}},
    "required": ["verdict", "supporting_genes", "conflicting_genes", "tests", "rationale"]}


_OUTPUT_SCHEMAS["blind_program"] = {"type":"object","additionalProperties":False,
    "properties": {k:{"type":"array","items":{"type":"string"},"maxItems":n}
                   for k,n in (("core",6),("checks",4),("against",4))},
    "required":["core","checks","against"]}


def _validate_hypothesis_transport(result, payload):
    required = _OUTPUT_SCHEMAS["hypothesis"]["required"]
    if set(result) != set(required) or result.get("verdict") not in ("strong", "partial", "weak", "contradicted"):
        raise ValueError("Invalid hypothesis output fields")
    observed = {str(m["gene"]) for m in payload.get("observed_markers", [])}
    for field in ("supporting_genes", "conflicting_genes"):
        genes = result[field]
        if (not isinstance(genes, list) or len(genes) > 6 or
                any(not isinstance(g, str) or g not in observed for g in genes) or len(set(genes)) != len(genes)):
            raise ValueError("Invalid observed hypothesis genes")
    if set(result["supporting_genes"]) & set(result["conflicting_genes"]):
        raise ValueError("Overlapping support and conflict")
    tests = result["tests"]
    if not isinstance(tests, list) or len(tests) > 4:
        raise ValueError("Invalid hypothesis test count")
    seen = set()
    for t in tests:
        if (not isinstance(t, dict) or set(t) != {"gene", "direction"} or
                not isinstance(t["gene"], str) or not t["gene"].strip() or len(t["gene"]) > 64 or
                t["gene"] in observed or t["gene"] in seen or t["direction"] not in ("enriched", "depleted")):
            raise ValueError("Invalid new gene test")
        seen.add(t["gene"])
    if not isinstance(result["rationale"], str) or len(result["rationale"]) > 300:
        raise ValueError("Invalid hypothesis rationale")



class OllamaBackend:
    """Local LLM transport matching LANTHIA's existing Backend protocol.

    `demo_mode=False` is intentional: this uses an actual model, unlike the
    scripted DemoBackend, so the benchmark may score its biological predictions.
    """

    demo_mode = False

    def __init__(self, model: str = "qwen2.5:3b", base_url: str = "http://127.0.0.1:11434",
                 timeout: float = 600, num_ctx: int = 16384, verbose: bool = True, num_predict: int = 768, max_attempts: int = 3):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.verbose = verbose
        self.num_predict = int(num_predict)
        self.max_attempts = int(max_attempts)
        if self.num_predict < 128 or self.max_attempts < 1:
            raise ValueError("Invalid generation budget or retry count")
        self.failures = []
        self.calls: list[dict[str, Any]] = []

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = (json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
                if payload is not None else None)
        req = Request(
            self.base_url + path,
            data=body,
            headers={"Content-Type": "application/json"} if body is not None else {},
            method="POST" if body is not None else "GET",
        )
        try:
            with urlopen(req, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            detail = exc.read(300).decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(
                "Cannot reach local Ollama. Start the Ollama application or run "
                "`ollama serve` on the SAME computer as the notebook kernel."
            ) from exc

    def check_ready(self) -> None:
        """Fail early when Ollama isn't running or the selected model isn't installed."""
        tags = self._request("/api/tags")
        available = {m.get("name", "") for m in tags.get("models", [])}
        # Ollama may expose an explicit :latest alias or an untagged name.
        aliases = {self.model, self.model + ":latest"}
        if ":" not in self.model:
            aliases.add(self.model + ":latest")
        if not (aliases & available):
            raise RuntimeError(
                f"Model {self.model!r} not installed locally. Run: "
                f"ollama pull {self.model}. Available: {sorted(available)}"
            )

    def respond(self, role: str, instructions: str,
                payload: dict[str, Any]) -> dict[str, Any]:
        if role not in _OUTPUT_SCHEMAS:
            raise ValueError(f"Unknown LANTHIA agent role: {role}")
        if self.verbose:
            print(f"  [local LLM] {role} → {self.model}", flush=True)
        messages = [
            {"role": "system", "content": instructions + "\nReturn valid JSON matching the schema."},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, allow_nan=False)},
        ]
        schema = deepcopy(_OUTPUT_SCHEMAS[role])
        if role == "blind_program":
            # Keep the schema small; exact vocabulary checks are performed by the host.
            # Unknown/duplicate symbols are logged and removed, not a transport retry.
            messages[0]["content"] += "\nReturn exactly three short arrays. Use exact names from the available list. No prose."
        if role == "hypothesis":
            genes = list(dict.fromkeys(str(m["gene"]) for m in payload.get("observed_markers", [])))
            for field in ("supporting_genes", "conflicting_genes"):
                if genes:
                    schema["properties"][field]["items"] = {"type": "string", "enum": genes}
                else:
                    schema["properties"][field]["maxItems"] = 0
            messages[0]["content"] += "\nReturn only the five required fields, max six distinct genes in each evidence list, four new tests, one short rationale. Stop at closing brace."
        if role in {"annotator", "evaluator_blind", "adjudicator"} and len(payload.get("clusters", [])) == 1:
            array = schema["properties"]["annotations"]
            array.update(minItems=1, maxItems=1)
            if payload["clusters"][0].get("cluster_id") == "target":
                array["items"]["properties"]["cluster_id"] = {"type": "string", "enum": ["target"]}
                array["items"]["required"].append("lineage")
            allowed = payload.get("candidate_labels") or payload.get("allowed_labels")
            if allowed:
                array["items"]["properties"]["label"] = {"type": "string", "enum": list(dict.fromkeys([*allowed, "Unassigned"]))}
        singleton = role in {"annotator", "evaluator_blind", "adjudicator"} and len(payload.get("clusters", [])) == 1
        if singleton:
            item = schema["properties"]["annotations"]["items"]
            # Small output contract; no optional long lists or subtype prose.
            keep = ["cluster_id", "lineage", "label", "supporting_genes", "rationale", "confidence"]
            item["properties"] = {k: item["properties"][k] for k in keep}
            item["required"] = keep
            item["additionalProperties"] = False
            genes = list(dict.fromkeys(str(m["gene"]) for m in payload["clusters"][0].get("markers", []) if "gene" in m))
            item["properties"]["supporting_genes"] = {"type": "array", "maxItems": 6, "items": {"type": "string", **({"enum": genes} if genes else {})}}
            item["properties"]["rationale"] = {"type": "string", "maxLength": 300}
            messages[0]["content"] += "\nFINAL OUTPUT CONTRACT: exactly one annotation, at most six distinct supporting genes, rationale one short sentence (max 300 characters). Omit subtype, state, alternatives and contradicting_genes. Stop after closing the JSON object."
        request = {
            "model": self.model, "messages": messages,
            "format": schema, "stream": False,
            "options": {"temperature": 0, "num_ctx": self.num_ctx,
                        "num_predict": self.num_predict, "repeat_penalty": 1.1},
        }
        for attempt in range(1, self.max_attempts + 1):
            if attempt > 1:
                request["options"]["temperature"] = 0.1
                request["options"]["seed"] = 42 + attempt
                request["messages"] = [*messages, {"role": "user", "content": "Return only the short JSON object. No repeated genes or explanations. Finish within the output budget."}]
                if self.verbose:
                    print(f"  [local LLM] retry {attempt}/{self.max_attempts}: {role}", flush=True)
            response = self._request("/api/chat", request)
            content = response.get("message", {}).get("content", "")
            try:
                if response.get("done_reason") == "length":
                    raise ValueError("Generation reached output limit")
                result = parse_json_response(content)
                if role == "blind_program":
                    if set(result) != {"core", "checks", "against"} or any(
                        not isinstance(result[k],list) or len(result[k])>n or
                        any(not isinstance(g,str) or len(g)>64 for g in result[k])
                        for k,n in (("core",6),("checks",4),("against",4))):
                        raise ValueError("Invalid blind-program structure")
                if role == "hypothesis":
                    _validate_hypothesis_transport(result, payload)
                if role in {"annotator", "evaluator_blind", "adjudicator"} and not isinstance(result.get("annotations"), list):
                    raise ValueError("Local Annotator omitted annotations array")
                if singleton:
                    rows = result["annotations"]
                    if len(rows) != 1 or not isinstance(rows[0], dict):
                        raise ValueError("Expected exactly one annotation")
                    row = rows[0]
                    if not all(k in row for k in keep):
                        raise ValueError("Missing singleton annotation fields")
                    markers = row["supporting_genes"]
                    if not isinstance(markers, list) or len(markers) > 6 or any(not isinstance(g, str) for g in markers) or len(set(markers)) != len(markers):
                        raise ValueError("Invalid or repetitive supporting genes")
                    if genes and not set(markers).issubset(genes):
                        raise ValueError("Supporting genes outside supplied evidence")
                    if not isinstance(row["rationale"], str) or len(row["rationale"]) > 300:
                        raise ValueError("Invalid rationale")
                    if not isinstance(row["label"], str) or not isinstance(row["lineage"], str) or row["confidence"] not in ("low", "medium", "high"):
                        raise ValueError("Invalid annotation fields")
                    if allowed and row["label"] not in [*allowed, "Unassigned"]:
                        raise ValueError("Label outside permitted vocabulary")
                if role == "evaluator" and "action" not in result:
                    raise ValueError("Local Evaluator omitted action")
            except (ValueError, TypeError) as exc:
                failure = {"role": role, "attempt": attempt, "error": str(exc),
                           "done_reason": response.get("done_reason"), "response_chars": len(content),
                           "response_excerpt": content[:1000], "payload": deepcopy(payload)}
                self.failures.append(failure)
                self.calls.append({"role": role, "attempt": attempt, "status": "invalid", "prompt_tokens": response.get("prompt_eval_count"), "generation_tokens": response.get("eval_count"), "duration_seconds": round(response.get("total_duration", 0) / 1e9, 2)})
                continue
            self.calls.append({"role": role, "attempt": attempt, "status": "ok", "prompt_tokens": response.get("prompt_eval_count"), "generation_tokens": response.get("eval_count"), "duration_seconds": round(response.get("total_duration", 0) / 1e9, 2)})
            return result
        if role == "blind_program":
            return {"technical_failure": True, "reason": "Malformed blind program after retries"}
        if role == "hypothesis":
            return {"technical_failure": True, "reason": "Malformed or truncated hypothesis after retries"}
        if singleton:
            if self.verbose:
                print(f"  [local LLM] {role}: retries exhausted; recording technical abstention", flush=True)
            return {"annotations": [{"cluster_id": payload["clusters"][0]["cluster_id"], "lineage": "Unknown", "label": "Unassigned", "supporting_genes": [], "rationale": "Technical abstention: malformed or truncated model output after retries.", "confidence": "low"}], "technical_failure": True}
        raise ValueError(f"{role}: malformed model output after {self.max_attempts} attempts; inspect backend.failures")
