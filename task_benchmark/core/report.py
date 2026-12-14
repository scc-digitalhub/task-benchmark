# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Reducers: results table, ``model.json`` and comparison (design section 7.5)."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from task_benchmark.core import registry
from task_benchmark.core.cluster import ClusterMap
from task_benchmark.core.evaluator import MetricSpec
from task_benchmark.core.result import CaseResult, json_safe

MODEL_SCHEMA_VERSION = "2.0"

_FIXED_COLUMNS = (
    "campaign", "case_id", "status", "reason", "failed_phase", "date",
    "task", "model", "model_source", "model_format", "runtime", "provisioner", "profile", "arch", "resources",
    "pattern", "concurrency", "dataset", "dataset_revision", "parameters", "adapter", "adapter_level",
    "requests", "scored_samples", "error_rate",
    "request_mean", "request_p50", "request_p95", "request_p99", "end_to_end_mean", "preprocess_mean",
    "time_per_unit", "throughput", "work_rate", "client_share",
    "dataset_prepare_s", "prepare_s", "deploy_s", "first_request_s",
)


def _metric_spec(case: Mapping[str, Any], metric: str) -> MetricSpec | None:
    names = [e.get("name") for e in case.get("evaluators", [])]
    if not names:
        try:
            from task_benchmark.core.task import get_task

            names = list(get_task(case["task"]).default_evaluators)
        except LookupError:
            return None
    for name in names:
        try:
            cls = registry.resolve("evaluator", name)
        except (LookupError, ImportError):
            continue
        spec = cls.metric_spec(metric) if hasattr(cls, "metric_spec") else None
        if spec is not None:
            return spec
    return None


def result_row(result: CaseResult) -> dict[str, Any]:
    """One row of the results table, values in base units."""
    case = result.case
    model = case.get("model", {})
    target = case.get("target", {})
    load = case.get("load", {})
    run = result.run
    row: dict[str, Any] = {
        "campaign": result.campaign,
        "case_id": result.case_id,
        "status": result.status,
        "reason": result.reason,
        "failed_phase": result.failed_phase,
        "date": result.environment.get("started_at"),
        "task": case.get("task"),
        "model": model.get("name"),
        "model_source": model.get("source"),
        "model_format": model.get("format"),
        "runtime": case.get("runtime", {}).get("name"),
        "provisioner": case.get("runtime", {}).get("provisioner"),
        "profile": target.get("profile"),
        "arch": target.get("arch"),
        "resources": json.dumps(target.get("resources") or {}, sort_keys=True),
        "pattern": load.get("pattern"),
        "concurrency": load.get("concurrency"),
        "dataset": case.get("dataset", {}).get("loader"),
        "dataset_revision": (result.dataset or {}).get("revision"),
        "parameters": json.dumps(case.get("parameters") or {}, sort_keys=True),
        "adapter": model.get("adapter") or model.get("invoker"),
    }
    for key in ("dataset_prepare_s", "prepare_s", "deploy_s", "first_request_s"):
        row[key] = result.lifecycle.get(key)
    if run is None:
        return row
    request = run.latency.get("request")
    row.update(
        {
            "adapter_level": run.adapter_level,
            "requests": run.requests,
            "scored_samples": run.scored_samples,
            "error_rate": run.error_rate,
            "request_mean": request.mean if request else None,
            "request_p50": request.p50 if request else None,
            "request_p95": request.p95 if request else None,
            "request_p99": request.p99 if request else None,
            "end_to_end_mean": run.latency["end_to_end"].mean if "end_to_end" in run.latency else None,
            "preprocess_mean": run.latency["preprocess"].mean if "preprocess" in run.latency else None,
            "time_per_unit": run.time_per_unit.get("value"),
            "throughput": run.throughput,
            "work_rate": run.work_rate.get("value"),
            "client_share": run.client_share,
        }
    )
    for name, value in run.quality.items():
        row[name] = value.value
        if value.interval is not None:
            row[f"{name}_low"], row[f"{name}_high"] = value.interval
    # One column per summary; with several labelled series of one name, the first is kept.
    for metric in run.runtime_metrics:
        if metric.status != "ok":
            continue
        for stat, value in metric.summary.items():
            row.setdefault(metric.name if stat == "value" else f"{metric.name}_{stat}", value)
        if metric.baseline:
            row.setdefault(f"{metric.name}_baseline_avg", metric.baseline.get("avg"))
    return row


def results_table(results: Iterable[CaseResult]) -> list[dict[str, Any]]:
    return [result_row(r) for r in results]


def write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    extra = sorted({key for row in rows for key in row} - set(_FIXED_COLUMNS))
    columns = list(_FIXED_COLUMNS) + extra
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in columns})


def _number(value: float, unit: str) -> str:
    return f"{value:.4g}{unit}"


def model_summaries(results: Iterable[CaseResult], cluster: ClusterMap | None = None) -> dict[str, dict[str, Any]]:
    """One ``model.json`` document per model, one testbed entry per ``ok`` case."""
    from task_benchmark.core.task import get_task

    documents: dict[str, dict[str, Any]] = {}
    for result in results:
        if result.status != "ok" or result.run is None:
            continue
        case = result.case
        model = case.get("model", {})
        name = model.get("name", "model")
        dataset = case.get("dataset", {})
        revision = (result.dataset or {}).get("revision") or "unknown"
        document = documents.setdefault(
            name,
            {
                "schemaVersion": MODEL_SCHEMA_VERSION,
                "type": str(model.get("format") or "unknown").upper(),
                "task": case.get("task"),
                "testDataset": f"{dataset.get('loader')}@{revision}",
                "testbed": [],
            },
        )
        run = result.run
        target = case.get("target", {})
        profile = target.get("profile", "")
        arch = target.get("arch")
        if cluster is not None:
            profile = cluster.profile(profile)
            arch = cluster.target(arch)
        handle = (result.deployment or {}).get("handle", {})
        load = case.get("load", {})
        request = run.latency.get("request")
        entry: dict[str, Any] = {
            "profile": profile,
            "target": arch or "",
            "service": handle.get("run_id") or (result.deployment or {}).get("endpoint") or "",
            "params": {
                "parameters": dict(case.get("parameters") or {}),
                "runtime": case.get("runtime", {}).get("name"),
                "adapter": model.get("adapter") or model.get("invoker"),
                "adapter_options": dict(model.get("adapter_options") or {}),
                "pattern": load.get("pattern"),
                "concurrency": load.get("concurrency"),
            },
            "resources": dict(target.get("resources") or {}),
            "avgInferenceTime": _number((request.mean or 0.0) * 1000, "ms") if request else "0ms",
            "avgThroughput": run.throughput,
            "avgInputSize": _number(run.request_bytes_mean or 0.0, "B"),
        }
        memory = next((m for m in run.runtime_metrics if m.name == "memory" and m.status == "ok"), None)
        if memory is not None and "avg" in memory.summary:
            entry["avgMemory"] = _number(memory.summary["avg"] / 1e6, "MB")
        power = next((m for m in run.runtime_metrics if m.name == "power" and m.status == "ok"), None)
        if power is not None and "avg" in power.summary:
            entry["avgConsumption"] = _number(power.summary["avg"], "W")
        try:
            primary = get_task(case["task"]).primary_metric
        except LookupError:
            primary = None
        value = run.quality.get(primary) if primary else None
        if primary and value is not None:
            spec = _metric_spec(case, primary)
            if spec is not None and spec.unit == "ratio" and spec.higher_is_better:
                entry["avgAccuracy"] = value.value
            entry["quality"] = {
                "name": primary,
                "value": value.value,
                "unit": spec.unit if spec else None,
                "higher_is_better": spec.higher_is_better if spec else None,
                "interval": list(value.interval) if value.interval else None,
                "n": value.n,
            }
        document["testbed"].append(entry)
    return documents


def comparison_markdown(rows: Sequence[Mapping[str, Any]], primary: str | None = None) -> str:
    """The figures of the results table, for people."""
    columns = ["model", "runtime", "profile", "pattern", "concurrency", "status"]
    if primary:
        columns.append(primary)
    columns += ["request_mean", "request_p95", "throughput", "cpu_avg", "memory_avg", "error_rate"]

    def cell(value: Any) -> str:
        if value is None or value == "":
            return ""
        if isinstance(value, float):
            return f"{value:.4g}"
        return str(value)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(cell(row.get(c)) for c in columns) + " |")
    return "# Comparison\n\nTimes in seconds, memory in bytes, CPU in cores.\n\n" + "\n".join(lines) + "\n"


def write_reports(results: Sequence[CaseResult], directory: Path, cluster: ClusterMap | None = None) -> list[Path]:
    """Write ``results.csv``, one ``model-<name>.json`` per model and ``comparison.md``."""
    directory.mkdir(parents=True, exist_ok=True)
    rows = results_table(results)
    written = [directory / "results.csv"]
    write_csv(rows, written[0])
    for name, document in model_summaries(results, cluster).items():
        path = directory / f"model-{name}.json"
        path.write_text(json.dumps(json_safe(document), indent=2), encoding="utf-8")
        written.append(path)
    primary = None
    if results:
        try:
            from task_benchmark.core.task import get_task

            primary = get_task(results[0].case["task"]).primary_metric
        except LookupError:
            primary = None
    path = directory / "comparison.md"
    path.write_text(comparison_markdown(rows, primary), encoding="utf-8")
    written.append(path)
    return written
