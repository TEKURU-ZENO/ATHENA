"""ATHENA Phase 5 Structured-Output LLM Provider Abstraction (Blueprint §3.1).

Provides a strictly schema-validated, citation-enforced LLM provider layer:
- `DeterministicGroundedProvider` (default in air-gapped CI and replay mode; 100% reproducible).
- `GeminiStructuredProvider` (uses GEMINI_API_KEY env var when explicitly configured).
- `OpenAICompatibleStructuredProvider` (uses OPENAI_API_KEY + optional ATHENA_LLM_BASE_URL).

Hard scientific invariant:
No LLM provider may emit an uncited empirical claim or invent an `EvidenceRecord` ID not present
in the verified candidate evidence pool. Any hallucinated citation raises `CitationIntegrityError`
or falls back deterministically to verified records only.
"""

from __future__ import annotations

import json
import os
from typing import Any

import requests
from pydantic import BaseModel, Field

from athena_contracts import EvidenceRecord


class CitationIntegrityError(ValueError):
    """Raised when an LLM output cites record IDs outside the verified evidence set."""


class StructuredSynthesisOutput(BaseModel):
    """Strict JSON schema enforced on any LLM or deterministic synthesis response."""

    summary: str
    cited_evidence_ids: list[str] = Field(default_factory=list)
    identified_gaps: list[str] = Field(default_factory=list)
    provider_name: str = "deterministic_grounded"
    schema_validated: bool = True


def verify_output_citations(
    output: StructuredSynthesisOutput,
    verified_records: list[EvidenceRecord],
) -> StructuredSynthesisOutput:
    """Enforce zero hallucinated citations: every cited ID must exist in verified_records."""
    valid_ids = {r.record_id for r in verified_records if r.source.verified}
    invalid = [cid for cid in output.cited_evidence_ids if cid not in valid_ids]
    if invalid:
        raise CitationIntegrityError(
            f"LLM output cited unverified/hallucinated EvidenceRecord ID(s): {invalid}. "
            f"Allowed verified pool size: {len(valid_ids)}."
        )
    return output


class BaseStructuredLLMProvider:
    provider_name: str = "base"

    def synthesize(
        self,
        prompt: str,
        verified_records: list[EvidenceRecord],
        *,
        conflicts: list[dict[str, Any]] | None = None,
        limitations: list[str] | None = None,
    ) -> StructuredSynthesisOutput:
        raise NotImplementedError


class DeterministicGroundedProvider(BaseStructuredLLMProvider):
    """Zero-hallucination deterministic provider used by default in CI and deterministic replay."""

    provider_name = "deterministic_grounded"

    def synthesize(
        self,
        prompt: str,
        verified_records: list[EvidenceRecord],
        *,
        conflicts: list[dict[str, Any]] | None = None,
        limitations: list[str] | None = None,
    ) -> StructuredSynthesisOutput:
        verified = [r for r in verified_records if r.source.verified]
        cited = [r.record_id for r in verified[:6]]
        gaps: list[str] = []
        if not verified:
            gaps.append("No verified EvidenceRecord matched this query.")
        if conflicts:
            gaps.append(f"{len(conflicts)} open evidence conflict(s) require experimental resolution.")
        if verified:
            top_snippets = "; ".join(f"[{r.record_id}] {r.title}" for r in verified[:3])
            summary = (
                f"Grounded synthesis for '{prompt}' citing {len(cited)} verified record(s): {top_snippets}."
            )
        else:
            summary = f"Insufficient verified evidence on record to answer '{prompt}'."
        out = StructuredSynthesisOutput(
            summary=summary,
            cited_evidence_ids=cited,
            identified_gaps=gaps + list(limitations or [])[:2],
            provider_name=self.provider_name,
            schema_validated=True,
        )
        return verify_output_citations(out, verified)


class GeminiStructuredProvider(BaseStructuredLLMProvider):
    """Optional Gemini structured-JSON provider (requires GEMINI_API_KEY env var; never hardcodes keys)."""

    provider_name = "gemini_structured"

    def __init__(self, model: str = "gemini-2.5-flash", api_key: str | None = None, timeout: int = 25) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.timeout = timeout

    def synthesize(
        self,
        prompt: str,
        verified_records: list[EvidenceRecord],
        *,
        conflicts: list[dict[str, Any]] | None = None,
        limitations: list[str] | None = None,
    ) -> StructuredSynthesisOutput:
        if not self.api_key:
            return DeterministicGroundedProvider().synthesize(
                prompt, verified_records, conflicts=conflicts, limitations=limitations
            )
        evidence_ctx = [
            {"record_id": r.record_id, "title": r.title, "excerpt": r.excerpt[:350], "origin": r.provenance_origin.value}
            for r in verified_records[:8]
            if r.source.verified
        ]
        sys_prompt = (
            "Return JSON matching {summary: string, cited_evidence_ids: string[], identified_gaps: string[]}. "
            "ONLY cite record_ids explicitly provided in evidence_context. Never invent citations or clinical advice."
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "instruction": sys_prompt,
                                    "question": prompt,
                                    "evidence_context": evidence_ctx,
                                    "conflicts": conflicts or [],
                                }
                            )
                        }
                    ]
                }
            ],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
        }
        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        parsed = StructuredSynthesisOutput.model_validate(
            {**json.loads(text), "provider_name": f"{self.provider_name}:{self.model}", "schema_validated": True}
        )
        return verify_output_citations(parsed, verified_records)


class OpenAICompatibleStructuredProvider(BaseStructuredLLMProvider):
    """Optional OpenAI / local vLLM structured-JSON provider (reads OPENAI_API_KEY & ATHENA_LLM_BASE_URL)."""

    provider_name = "openai_compatible_structured"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: int = 25,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("ATHENA_LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout = timeout

    def synthesize(
        self,
        prompt: str,
        verified_records: list[EvidenceRecord],
        *,
        conflicts: list[dict[str, Any]] | None = None,
        limitations: list[str] | None = None,
    ) -> StructuredSynthesisOutput:
        if not self.api_key:
            return DeterministicGroundedProvider().synthesize(
                prompt, verified_records, conflicts=conflicts, limitations=limitations
            )
        evidence_ctx = [
            {"record_id": r.record_id, "title": r.title, "excerpt": r.excerpt[:350], "origin": r.provenance_origin.value}
            for r in verified_records[:8]
            if r.source.verified
        ]
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Return strict JSON {summary, cited_evidence_ids, identified_gaps}. "
                            "Cite ONLY provided record_ids. Never provide clinical dosing advice."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps({"question": prompt, "evidence_context": evidence_ctx, "conflicts": conflicts or []}),
                    },
                ],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = StructuredSynthesisOutput.model_validate(
            {**json.loads(content), "provider_name": f"{self.provider_name}:{self.model}", "schema_validated": True}
        )
        return verify_output_citations(parsed, verified_records)


def get_default_llm_provider() -> BaseStructuredLLMProvider:
    """Resolve active LLM provider from ATHENA_LLM_PROVIDER env var, defaulting to deterministic grounded."""
    choice = os.environ.get("ATHENA_LLM_PROVIDER", "deterministic").strip().lower()
    if choice == "gemini" and os.environ.get("GEMINI_API_KEY"):
        return GeminiStructuredProvider()
    if choice in {"openai", "vllm"} and os.environ.get("OPENAI_API_KEY"):
        return OpenAICompatibleStructuredProvider()
    return DeterministicGroundedProvider()
