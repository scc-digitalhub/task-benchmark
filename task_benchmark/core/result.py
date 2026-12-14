# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Result model, version 2 (design section 8)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from task_benchmark.core.evaluator import MetricValue

SCHEMA_VERSION = "2.0"
SCHEMA_PATH = Path(__file__).resolve().parents[2] / "json" / "result_schema.json"


@dataclass(frozen=True)
class LatencyStats:
    count: int
    mean: float | None = None
    p50: float | None = None
    p95: float | None = None
    p99: float | None = None
    min: float | None = None
    max: float | None = None

    @classmethod
    def from_values(cls, values: Sequence[float]) -> LatencyStats:
        if not values:
            return cls(count=0)
        array = np.asarray(values, dtype=float)
        p50, p95, p99 = (float(v) for v in np.percentile(array, [50, 95, 99]))
        return cls(
            count=len(values),
            mean=float(array.mean()),
            p50=p50,
            p95=p95,
            p99=p99,
            min=float(array.min()),
            max=float(array.max()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LatencyStats:
        return cls(**dict(data))


@dataclass(frozen=True)
class ErrorRecord:
    sample_id: str
    error: str  # exception type
    message: str = ""
    round: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"sample_id": self.sample_id, "error": self.error, "message": self.message, "round": self.round}


@dataclass(frozen=True)
class RoundResult:
    index: int
    window: tuple[float, float]
    requests: int
    errors: int
    request_mean: float | None
    throughput: float
    work_rate: float
    passes: int  # complete or partial passes over the dataset

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "window": {"from": self.window[0], "to": self.window[1]},
            "requests": self.requests,
            "errors": self.errors,
            "request_mean": self.request_mean,
            "throughput": self.throughput,
            "work_rate": self.work_rate,
            "passes": self.passes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RoundResult:
        data = dict(data)
        window = data.pop("window")
        return cls(window=(window["from"], window["to"]), **data)


@dataclass(frozen=True)
class RuntimeMetric:
    """One labelled entry of the runtime metrics of a run."""

    name: str
    unit: str
    scope: str
    source: str
    status: Literal["ok", "empty", "failed"]
    labels: Mapping[str, str] = field(default_factory=dict)
    points: int = 0
    summary: Mapping[str, float] = field(default_factory=dict)
    baseline: Mapping[str, float] | None = None
    reason: str | None = None
    clock_offset_s: float | None = None
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.name,
            "unit": self.unit,
            "scope": self.scope,
            "source": self.source,
            "labels": dict(self.labels),
            "status": self.status,
            "points": self.points,
            "summary": dict(self.summary),
        }
        for key in ("baseline", "reason", "clock_offset_s", "warning"):
            value = getattr(self, key)
            if value is not None:
                data[key] = dict(value) if isinstance(value, Mapping) else value
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuntimeMetric:
        return cls(**dict(data))


@dataclass(frozen=True)
class RunResult:
    """What the run layer returns for one benchmark."""

    task: str
    requests: int
    scored_samples: int
    quality: Mapping[str, MetricValue]
    latency: Mapping[str, LatencyStats]
    time_per_unit: Mapping[str, Any]
    throughput: float
    work_rate: Mapping[str, Any]
    client_share: float | None
    errors: Sequence[ErrorRecord]
    error_rate: float
    rounds: Sequence[RoundResult]
    spread: Mapping[str, Mapping[str, float]]
    runtime_metrics: Sequence[RuntimeMetric]
    first_request_s: float | None = None
    adapter_level: str | None = None
    concurrency: int = 1
    aborted: bool = False
    abort_reason: str | None = None
    request_bytes_mean: float | None = None
    response_bytes_mean: float | None = None
    warnings: Sequence[str] = ()
    series: Mapping[str, Any] | None = None
    #: Settings of each evaluator, by evaluator name: what the quality metrics depend on.
    evaluators: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    @property
    def windows(self) -> list[tuple[float, float]]:
        return [r.window for r in self.rounds]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "requests": self.requests,
            "scored_samples": self.scored_samples,
            "quality": {name: value.to_dict() for name, value in self.quality.items()},
            "evaluators": {name: dict(settings) for name, settings in self.evaluators.items()},
            "latency": {name: stats.to_dict() for name, stats in self.latency.items()},
            "time_per_unit": dict(self.time_per_unit),
            "throughput": self.throughput,
            "work_rate": dict(self.work_rate),
            "client_share": self.client_share,
            "concurrency": self.concurrency,
            "first_request_s": self.first_request_s,
            "adapter_level": self.adapter_level,
            "request_bytes_mean": self.request_bytes_mean,
            "response_bytes_mean": self.response_bytes_mean,
            "errors": {
                "count": len(self.errors),
                "rate": self.error_rate,
                "samples": [e.to_dict() for e in self.errors],
            },
            "aborted": self.aborted,
            "abort_reason": self.abort_reason,
            "rounds": [r.to_dict() for r in self.rounds],
            "spread": {name: dict(values) for name, values in self.spread.items()},
            "runtime_metrics": [m.to_dict() for m in self.runtime_metrics],
            "warnings": list(self.warnings),
            "series": self.series,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunResult:
        errors = data.get("errors", {})
        return cls(
            task=data["task"],
            requests=data["requests"],
            scored_samples=data["scored_samples"],
            quality={
                name: MetricValue(
                    value=v["value"],
                    n=v["n"],
                    interval=tuple(v["interval"]) if v.get("interval") else None,  # type: ignore[arg-type]
                )
                for name, v in data.get("quality", {}).items()
            },
            latency={name: LatencyStats.from_dict(v) for name, v in data.get("latency", {}).items()},
            time_per_unit=data.get("time_per_unit", {}),
            throughput=data.get("throughput", 0.0),
            work_rate=data.get("work_rate", {}),
            client_share=data.get("client_share"),
            errors=[ErrorRecord(**e) for e in errors.get("samples", [])],
            error_rate=errors.get("rate", 0.0),
            rounds=[RoundResult.from_dict(r) for r in data.get("rounds", [])],
            spread=data.get("spread", {}),
            runtime_metrics=[RuntimeMetric.from_dict(m) for m in data.get("runtime_metrics", [])],
            first_request_s=data.get("first_request_s"),
            adapter_level=data.get("adapter_level"),
            concurrency=data.get("concurrency", 1),
            aborted=data.get("aborted", False),
            abort_reason=data.get("abort_reason"),
            request_bytes_mean=data.get("request_bytes_mean"),
            response_bytes_mean=data.get("response_bytes_mean"),
            warnings=tuple(data.get("warnings", ())),
            series=data.get("series"),
            evaluators=data.get("evaluators", {}),
        )


CaseStatus = Literal["ok", "failed", "skipped"]


@dataclass(frozen=True)
class CaseResult:
    """The outcome of one case: the run result with the context of the case."""

    campaign: str
    case_id: str
    status: CaseStatus
    case: Mapping[str, Any]
    reason: str | None = None
    failed_phase: str | None = None
    dataset: Mapping[str, Any] | None = None
    deployment: Mapping[str, Any] | None = None
    driver: Mapping[str, Any] = field(default_factory=dict)
    lifecycle: Mapping[str, float] = field(default_factory=dict)
    run: RunResult | None = None
    environment: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "campaign": self.campaign,
            "case_id": self.case_id,
            "status": self.status,
            "reason": self.reason,
            "failed_phase": self.failed_phase,
            "case": dict(self.case),
            "dataset": dict(self.dataset) if self.dataset is not None else None,
            "deployment": dict(self.deployment) if self.deployment is not None else None,
            "driver": dict(self.driver),
            "lifecycle": dict(self.lifecycle),
            "run": self.run.to_dict() if self.run is not None else None,
            "environment": dict(self.environment),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CaseResult:
        run = data.get("run")
        return cls(
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            campaign=data["campaign"],
            case_id=data["case_id"],
            status=data["status"],
            reason=data.get("reason"),
            failed_phase=data.get("failed_phase"),
            case=data.get("case", {}),
            dataset=data.get("dataset"),
            deployment=data.get("deployment"),
            driver=data.get("driver", {}),
            lifecycle=data.get("lifecycle", {}),
            run=RunResult.from_dict(run) if run else None,
            environment=data.get("environment", {}),
        )

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(json_safe(self.to_dict()), allow_nan=False, **kwargs)


def json_safe(value: Any) -> Any:
    """Plain JSON values: NaN and infinity become None, tuples become lists."""
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if value is None or isinstance(value, (str, int)):
        return value
    return _json_default(value)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    raise TypeError(f"Not JSON serialisable: {type(value).__name__}")


def validate_document(document: Mapping[str, Any]) -> None:
    """Validate a result document against ``json/result_schema.json``.

    Needs the optional ``jsonschema`` package.
    """
    import jsonschema

    with SCHEMA_PATH.open(encoding="utf-8") as source:
        schema = json.load(source)
    jsonschema.validate(document, schema)
