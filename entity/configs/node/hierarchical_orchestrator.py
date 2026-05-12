"""Hierarchical multi-orchestrator node configuration."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping

from entity.configs.base import (
    BaseConfig,
    ChildKey,
    ConfigError,
    ConfigFieldSpec,
    ensure_list,
    extend_path,
    optional_bool,
    optional_str,
    require_mapping,
    require_str,
)
from entity.configs.node.subgraph import SubgraphConfig


def _optional_int(data: Mapping[str, Any], key: str, path: str, default: int) -> int:
    if key not in data or data[key] is None:
        return default
    value = data[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigError("expected integer", extend_path(path, key))
    return value


def _optional_float(data: Mapping[str, Any], key: str, path: str, default: float) -> float:
    if key not in data or data[key] is None:
        return default
    value = data[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError("expected number", extend_path(path, key))
    return float(value)


def _string_list(value: Any, path: str) -> List[str]:
    values = ensure_list(value)
    result: List[str] = []
    for idx, item in enumerate(values):
        if not isinstance(item, str):
            raise ConfigError("expected string", extend_path(path, f"[{idx}]"))
        if item.strip():
            result.append(item.strip())
    return result


@dataclass
class SubOrchestratorConfig(BaseConfig):
    """A child orchestrator managed by the master orchestrator."""

    id: str
    role: str = ""
    route_datasets: List[str] = field(default_factory=list)
    route_keywords: List[str] = field(default_factory=list)
    is_judge: bool = False
    subgraph: SubgraphConfig | None = None

    FIELD_SPECS = {
        "id": ConfigFieldSpec(
            name="id",
            display_name="Sub-Orchestrator ID",
            type_hint="str",
            required=True,
            description="Stable identifier used in routing traces and fusion results.",
        ),
        "role": ConfigFieldSpec(
            name="role",
            display_name="Role",
            type_hint="text",
            required=False,
            description="Human-readable specialization of this sub-orchestrator.",
        ),
        "route_datasets": ConfigFieldSpec(
            name="route_datasets",
            display_name="Route Datasets",
            type_hint="list[str]",
            required=False,
            description="Dataset tags this sub-orchestrator is suited for, such as gsm, mmlu, or srdd.",
        ),
        "route_keywords": ConfigFieldSpec(
            name="route_keywords",
            display_name="Route Keywords",
            type_hint="list[str]",
            required=False,
            description="Task text keywords that should increase this sub-orchestrator's route score.",
        ),
        "is_judge": ConfigFieldSpec(
            name="is_judge",
            display_name="Judge",
            type_hint="bool",
            required=False,
            default=False,
            description="Whether this sub-orchestrator should be held back for disagreement resolution.",
        ),
        "subgraph": ConfigFieldSpec(
            name="subgraph",
            display_name="Subgraph",
            type_hint="SubgraphConfig",
            required=True,
            description="Inline or file-backed subgraph executed by this sub-orchestrator.",
            child=SubgraphConfig,
        ),
    }

    CHILD_ROUTES = {ChildKey(field="subgraph"): SubgraphConfig}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, path: str) -> "SubOrchestratorConfig":
        mapping = require_mapping(data, path)
        orch_id = require_str(mapping, "id", path)
        role = optional_str(mapping, "role", path) or ""
        is_judge = optional_bool(mapping, "is_judge", path, default=False)
        if "subgraph" not in mapping or mapping["subgraph"] is None:
            raise ConfigError("sub_orchestrator requires subgraph", extend_path(path, "subgraph"))
        return cls(
            id=orch_id,
            role=role,
            route_datasets=_string_list(mapping.get("route_datasets"), extend_path(path, "route_datasets")),
            route_keywords=_string_list(mapping.get("route_keywords"), extend_path(path, "route_keywords")),
            is_judge=bool(is_judge),
            subgraph=SubgraphConfig.from_dict(mapping["subgraph"], path=extend_path(path, "subgraph")),
            path=path,
        )

    def validate(self) -> None:
        if not self.id.strip():
            raise ConfigError("id cannot be empty", extend_path(self.path, "id"))
        if self.subgraph is None:
            raise ConfigError("subgraph is required", extend_path(self.path, "subgraph"))


@dataclass
class HierarchicalOrchestratorConfig(BaseConfig):
    """Configuration for the master orchestrator node."""

    top_k: int = 3
    disagreement_threshold: float = 0.45
    enable_judge: bool = True
    trace: bool = True
    sub_orchestrators: List[SubOrchestratorConfig] = field(default_factory=list)

    FIELD_SPECS = {
        "top_k": ConfigFieldSpec(
            name="top_k",
            display_name="Top K",
            type_hint="int",
            required=False,
            default=3,
            description="Number of sub-orchestrators to run in parallel before optional judge resolution.",
        ),
        "disagreement_threshold": ConfigFieldSpec(
            name="disagreement_threshold",
            display_name="Disagreement Threshold",
            type_hint="float",
            required=False,
            default=0.45,
            description="Run a judge sub-orchestrator when weighted disagreement reaches this threshold.",
        ),
        "enable_judge": ConfigFieldSpec(
            name="enable_judge",
            display_name="Enable Judge",
            type_hint="bool",
            required=False,
            default=True,
            description="Allow a judge sub-orchestrator to resolve high-disagreement answers.",
        ),
        "trace": ConfigFieldSpec(
            name="trace",
            display_name="Write Trace",
            type_hint="bool",
            required=False,
            default=True,
            description="Persist routing, sub-orchestrator outputs, fusion weights, token use, and latency.",
        ),
        "sub_orchestrators": ConfigFieldSpec(
            name="sub_orchestrators",
            display_name="Sub-Orchestrators",
            type_hint="list[SubOrchestratorConfig]",
            required=True,
            description="Child orchestrators available to the master orchestrator.",
            child=SubOrchestratorConfig,
        ),
    }

    CHILD_ROUTES = {ChildKey(field="sub_orchestrators"): SubOrchestratorConfig}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, path: str) -> "HierarchicalOrchestratorConfig":
        mapping = require_mapping(data, path)
        raw_orchestrators = ensure_list(mapping.get("sub_orchestrators"))
        sub_orchestrators = [
            SubOrchestratorConfig.from_dict(item, path=extend_path(path, f"sub_orchestrators[{idx}]"))
            for idx, item in enumerate(raw_orchestrators)
        ]
        return cls(
            top_k=_optional_int(mapping, "top_k", path, 3),
            disagreement_threshold=_optional_float(mapping, "disagreement_threshold", path, 0.45),
            enable_judge=bool(optional_bool(mapping, "enable_judge", path, default=True)),
            trace=bool(optional_bool(mapping, "trace", path, default=True)),
            sub_orchestrators=sub_orchestrators,
            path=path,
        )

    def validate(self) -> None:
        if self.top_k <= 0:
            raise ConfigError("top_k must be positive", extend_path(self.path, "top_k"))
        if not (0.0 <= self.disagreement_threshold <= 1.0):
            raise ConfigError(
                "disagreement_threshold must be between 0 and 1",
                extend_path(self.path, "disagreement_threshold"),
            )
        if not self.sub_orchestrators:
            raise ConfigError("at least one sub_orchestrator is required", extend_path(self.path, "sub_orchestrators"))
        ids = [item.id for item in self.sub_orchestrators]
        duplicates = sorted({item for item in ids if ids.count(item) > 1})
        if duplicates:
            raise ConfigError(
                f"duplicate sub_orchestrator ids: {', '.join(duplicates)}",
                extend_path(self.path, "sub_orchestrators"),
            )
