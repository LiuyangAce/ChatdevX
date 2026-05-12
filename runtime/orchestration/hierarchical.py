"""Core logic for hierarchical multi-orchestrator routing and fusion."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class OrchestratorCandidate:
    """A sub-orchestrator available to the master orchestrator."""

    id: str
    role: str = ""
    route_datasets: tuple[str, ...] = ()
    route_keywords: tuple[str, ...] = ()
    route_score: float = 0.5
    is_judge: bool = False


@dataclass
class OrchestratorResult:
    """Normalized result returned by a sub-orchestrator."""

    orchestrator_id: str
    answer: str
    confidence: float = 0.5
    reasoning_summary: str = ""
    verifier_score: float = 0.5
    estimated_cost: float = 0.0
    status: str = "ok"
    raw_output: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class WeightedResult:
    """A normalized result plus its master-fusion weight."""

    result: OrchestratorResult
    route_score: float
    cost_efficiency: float
    weight: float
    extracted_answer: str


@dataclass
class FusionResult:
    """Final master-orchestrator decision."""

    answer: str
    confidence: float
    dataset: str
    selected_orchestrator: str | None
    weighted_results: list[WeightedResult]
    disagreement: float
    needs_judge: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "confidence": self.confidence,
            "dataset": self.dataset,
            "selected_orchestrator": self.selected_orchestrator,
            "disagreement": self.disagreement,
            "needs_judge": self.needs_judge,
            "weighted_results": [
                {
                    "orchestrator_id": item.result.orchestrator_id,
                    "answer": item.result.answer,
                    "extracted_answer": item.extracted_answer,
                    "confidence": item.result.confidence,
                    "verifier_score": item.result.verifier_score,
                    "estimated_cost": item.result.estimated_cost,
                    "route_score": item.route_score,
                    "cost_efficiency": item.cost_efficiency,
                    "weight": item.weight,
                    "status": item.result.status,
                    "reasoning_summary": item.result.reasoning_summary,
                }
                for item in self.weighted_results
            ],
        }


def clamp01(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(number) or math.isinf(number):
        return default
    return max(0.0, min(1.0, number))


def _coerce_cost(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(number) or math.isinf(number) or number < 0:
        return 0.0
    return number


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from free-form model output."""

    stripped = text.strip()
    if not stripped:
        return None

    candidates = [stripped]
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        candidates.insert(0, fence_match.group(1))

    object_match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if object_match:
        candidates.append(object_match.group(0))

    for candidate in candidates:
        try:
            loaded = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(loaded, dict):
            return loaded
    return None


def parse_orchestrator_output(orchestrator_id: str, text: str) -> OrchestratorResult:
    """Parse a sub-orchestrator response into the standard protocol.

    The preferred protocol is JSON with answer/confidence/reasoning_summary/
    verifier_score/estimated_cost/status. Free-form text falls back to a valid,
    low-assumption result so legacy subgraphs can still participate.
    """

    if _looks_like_model_error(text):
        return OrchestratorResult(
            orchestrator_id=orchestrator_id,
            answer="",
            confidence=0.0,
            reasoning_summary=text.strip()[:500],
            verifier_score=0.0,
            estimated_cost=0.0,
            status="failed",
            raw_output=text,
        )

    payload = extract_json_object(text)
    if payload is None:
        fallback_answer = text.strip()
        return OrchestratorResult(
            orchestrator_id=orchestrator_id,
            answer=fallback_answer,
            confidence=0.5 if fallback_answer else 0.0,
            reasoning_summary="",
            verifier_score=0.5 if fallback_answer else 0.0,
            estimated_cost=0.0,
            status="ok" if fallback_answer else "empty",
            raw_output=text,
        )

    answer = str(payload.get("answer", "")).strip()
    status = str(payload.get("status", "ok") or "ok").strip().lower()
    return OrchestratorResult(
        orchestrator_id=orchestrator_id,
        answer=answer,
        confidence=clamp01(payload.get("confidence"), default=0.5 if answer else 0.0),
        reasoning_summary=str(payload.get("reasoning_summary", "") or ""),
        verifier_score=clamp01(payload.get("verifier_score"), default=0.5 if answer else 0.0),
        estimated_cost=_coerce_cost(payload.get("estimated_cost", 0.0)),
        status=status,
        raw_output=text,
        metadata={k: v for k, v in payload.items() if k not in _PROTOCOL_KEYS},
    )


_PROTOCOL_KEYS = {
    "answer",
    "confidence",
    "reasoning_summary",
    "verifier_score",
    "estimated_cost",
    "status",
}


def _looks_like_model_error(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(
        marker in lowered
        for marker in (
            "error calling model",
            "badrequesterror",
            "invalid_request_error",
            "traceback (most recent call last)",
        )
    )


def infer_dataset(task: Mapping[str, Any] | str) -> str:
    if isinstance(task, Mapping):
        dataset = task.get("dataset")
        if isinstance(dataset, str) and dataset.strip():
            return dataset.strip().lower()
        text = " ".join(
            str(task.get(key, ""))
            for key in ("id", "question", "prompt")
            if task.get(key) is not None
        )
    else:
        text = str(task)

    lowered = text.lower()
    if "gsm" in lowered or re.search(r"\b\d+\s*[\+\-\*/]\s*\d+", lowered):
        return "gsm"
    if "mmlu" in lowered or re.search(r"\b[ABCD]\)", text):
        return "mmlu"
    if "srdd" in lowered:
        return "srdd"
    return "unknown"


def task_text(task: Mapping[str, Any] | str) -> str:
    if isinstance(task, Mapping):
        question = task.get("question") or task.get("prompt") or task.get("input") or ""
        choices = task.get("choices")
        if isinstance(choices, Mapping):
            choice_text = " ".join(f"{key}: {value}" for key, value in choices.items())
        elif isinstance(choices, list):
            choice_text = " ".join(str(item) for item in choices)
        else:
            choice_text = str(choices or "")
        return f"{question} {choice_text}".strip()
    return str(task)


def route_candidates(
    task: Mapping[str, Any] | str,
    candidates: Iterable[OrchestratorCandidate],
    *,
    top_k: int,
) -> list[OrchestratorCandidate]:
    """Rank sub-orchestrators by dataset hints and keyword overlap."""

    dataset = infer_dataset(task)
    lowered_text = task_text(task).lower()
    scored: list[OrchestratorCandidate] = []

    for candidate in candidates:
        score = 0.25
        if dataset != "unknown" and dataset in {item.lower() for item in candidate.route_datasets}:
            score += 0.45
        keyword_hits = sum(1 for kw in candidate.route_keywords if kw.lower() in lowered_text)
        if candidate.route_keywords:
            score += 0.30 * min(1.0, keyword_hits / max(1, len(candidate.route_keywords)))
        elif not candidate.route_datasets:
            score += 0.10
        if candidate.is_judge:
            score -= 0.15
        scored.append(
            OrchestratorCandidate(
                id=candidate.id,
                role=candidate.role,
                route_datasets=candidate.route_datasets,
                route_keywords=candidate.route_keywords,
                route_score=clamp01(score, default=0.25),
                is_judge=candidate.is_judge,
            )
        )

    scored.sort(key=lambda item: (item.route_score, not item.is_judge, item.id), reverse=True)
    effective_top_k = max(1, min(top_k, len(scored)))
    return scored[:effective_top_k]


def extract_answer(answer: str, dataset: str) -> str:
    """Normalize answers for dataset-aware voting."""

    text = str(answer or "").strip()
    dataset = (dataset or "").lower()
    if dataset in {"mmlu", "srdd"}:
        match = re.search(r"\b([A-D])\b", text.upper())
        if match:
            return match.group(1)
    if dataset == "gsm":
        matches = re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", text)
        if matches:
            return matches[-1].replace(",", "")
    return text.lower()


def _cost_efficiency(cost: float) -> float:
    if cost <= 0:
        return 1.0
    if cost <= 1:
        return clamp01(1.0 - (cost * 0.5), default=0.5)
    return 1.0 / (1.0 + math.log10(cost + 1.0))


def _result_weight(result: OrchestratorResult, route_score: float) -> tuple[float, float]:
    cost_efficiency = _cost_efficiency(result.estimated_cost)
    weight = (
        0.35 * clamp01(result.verifier_score, default=0.5)
        + 0.30 * clamp01(result.confidence, default=0.5)
        + 0.20 * clamp01(route_score, default=0.5)
        + 0.15 * cost_efficiency
    )
    if result.status not in _SUCCESS_STATUSES:
        weight *= 0.35
    if not str(result.answer).strip():
        weight = 0.0
    return cost_efficiency, weight


_SUCCESS_STATUSES = {
    "ok",
    "success",
    "completed",
    "complete",
    "correct",
    "solved",
    "confirmed",
    "verified",
}


def fuse_results(
    results: list[OrchestratorResult],
    route_scores: Mapping[str, float],
    *,
    dataset: str,
    disagreement_threshold: float = 0.45,
) -> FusionResult:
    """Fuse sub-orchestrator results with the fixed reproducible formula."""

    weighted: list[WeightedResult] = []
    for result in results:
        route_score = clamp01(route_scores.get(result.orchestrator_id, 0.5), default=0.5)
        cost_efficiency, weight = _result_weight(result, route_score)
        weighted.append(
            WeightedResult(
                result=result,
                route_score=route_score,
                cost_efficiency=cost_efficiency,
                weight=weight,
                extracted_answer=extract_answer(result.answer, dataset),
            )
        )

    if not weighted:
        return FusionResult(
            answer="",
            confidence=0.0,
            dataset=dataset,
            selected_orchestrator=None,
            weighted_results=[],
            disagreement=0.0,
            needs_judge=False,
        )

    votes: dict[str, float] = {}
    for item in weighted:
        if item.extracted_answer:
            votes[item.extracted_answer] = votes.get(item.extracted_answer, 0.0) + item.weight

    if votes:
        selected_answer, selected_weight = max(votes.items(), key=lambda pair: pair[1])
    else:
        best_item = max(weighted, key=lambda item: item.weight)
        selected_answer, selected_weight = best_item.result.answer, best_item.weight

    total_weight = sum(max(0.0, item.weight) for item in weighted)
    confidence = selected_weight / total_weight if total_weight else 0.0
    disagreement = 1.0 - confidence if len({item.extracted_answer for item in weighted if item.extracted_answer}) > 1 else 0.0
    selected_item = max(
        (item for item in weighted if item.extracted_answer == selected_answer),
        key=lambda item: item.weight,
        default=max(weighted, key=lambda item: item.weight),
    )
    final_answer = selected_answer if dataset in {"gsm", "mmlu", "srdd"} else selected_item.result.answer

    return FusionResult(
        answer=final_answer,
        confidence=clamp01(confidence, default=0.0),
        dataset=dataset,
        selected_orchestrator=selected_item.result.orchestrator_id,
        weighted_results=weighted,
        disagreement=clamp01(disagreement, default=0.0),
        needs_judge=disagreement >= disagreement_threshold,
    )
