# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""``digitalhub`` sink: benchmark results in the platform (design section 10.5, roadmap M5.4).

A case result is written three ways, each optional and each failing alone:

- **run metrics**: the scalar figures of the run with ``run.log_metrics``, on
  the run named in the options or else on the serve run of the case (the
  platform record of the deployment that was measured);
- **artifact**: the whole result document with ``log_artifact``, named after
  the campaign and the case and labelled with them;
- **model metrics**: the same figures on the Model entity of the source model
  with ``model.log_metrics``, keyed by profile (``<profile>.<metric>``), so one
  model collects the figures of every device it ran on.

Every result gets its artifact, failed ones included; metrics are logged only
for results with status ``ok``.
"""

from __future__ import annotations

import json
import logging
import math
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

from task_benchmark.core.provisioner import LABEL_CAMPAIGN, LABEL_CASE, LABEL_TOOL, TOOL_NAME
from task_benchmark.core.result import CaseResult

logger = logging.getLogger(__name__)

_MODEL_KEY = re.compile(r"^store://([^/]+)/model/")
_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")
LATENCY_PHASES = ("end_to_end", "request")
LATENCY_STATS = ("mean", "p50", "p95", "p99")


def metric_key(text: str) -> str:
    """A metric name safe in a Core URL path: letters, digits, ``_``, ``.``, ``-``."""
    return _UNSAFE.sub("_", text).strip("_")


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def scalar_metrics(result: CaseResult) -> dict[str, float]:
    """The scalar figures of a result, flat: quality, latency, throughput, runtime metrics."""
    metrics: dict[str, float] = {}

    def put(name: str, value: Any) -> None:
        number = _number(value)
        if number is not None:
            metrics[metric_key(name)] = number

    run = result.run
    if run is None:
        return metrics
    for name, value in run.quality.items():
        put(name, value.value)
    for phase in LATENCY_PHASES:
        stats = run.latency.get(phase)
        if stats is not None:
            data = stats.to_dict()
            for stat in LATENCY_STATS:
                put(f"latency_{phase}_{stat}_s", data.get(stat))
    put("throughput_rps", run.throughput)
    put("time_per_unit_s", (run.time_per_unit or {}).get("value"))
    put("error_rate", run.error_rate)
    by_name: dict[str, list[Any]] = {}
    for metric in run.runtime_metrics:
        if metric.status == "ok":
            by_name.setdefault(metric.name, []).append(metric)
    for name, entries in by_name.items():
        if len(entries) == 1:  # several labelled series of one name have no single figure
            for stat, value in entries[0].summary.items():
                put(f"{name}_{stat}", value)
    # The case runner copies it into the lifecycle; a result built without one still has it on the run.
    put("first_request_s", (result.lifecycle or {}).get("first_request_s", run.first_request_s))
    put("deploy_s", (result.lifecycle or {}).get("deploy_s"))
    return metrics


def _sdk() -> Any:
    try:
        import digitalhub
    except ImportError as exc:  # pragma: no cover - depends on the installed extras
        raise ImportError("The digitalhub sink needs the 'digitalhub' extra") from exc
    return digitalhub


class DigitalHubSink:
    """Writes case results to DigitalHub: run metrics, an artifact, model metrics.

    Options:

    - ``project``: where artifacts go and runs are looked up; by default the
      project of the deployment of each result;
    - ``run``: a run, or its identifier, to log the metrics on (in a
      benchmark job, the job run); by default the serve run of the case;
    - ``run_metrics``, ``artifact``, ``model_metrics``: what to write (all
      true by default);
    - ``artifact_name``: a template with ``{campaign}`` and ``{case_id}``,
      ``benchmark-{campaign}-{case_id}`` by default;
    - ``model``: the key of the Model entity to log on, by default the
      model source of the case when it is a ``store://`` model;
    - ``model_key``: a template with ``{profile}``, ``{runtime}`` and
      ``{name}``, ``{profile}.{name}`` by default.
    """

    name: ClassVar[str] = "digitalhub"

    def __init__(
        self,
        *,
        project: str | None = None,
        run: Any = None,
        run_metrics: bool = True,
        artifact: bool = True,
        model_metrics: bool = True,
        artifact_name: str = "benchmark-{campaign}-{case_id}",
        model: str | None = None,
        model_key: str = "{profile}.{name}",
        sdk: Any = None,
    ) -> None:
        self.project = project
        self.run = run
        self.write_run_metrics = bool(run_metrics)
        self.write_artifact = bool(artifact)
        self.write_model_metrics = bool(model_metrics)
        self.artifact_name = artifact_name
        self.model = model
        self.model_key = model_key
        self._sdk = sdk
        #: What the last ``write`` did, per channel: the target or the reason it was skipped.
        self.last: dict[str, str] = {}

    @property
    def sdk(self) -> Any:
        if self._sdk is None:
            self._sdk = _sdk()
        return self._sdk

    # ------------------------------------------------------------------

    def _project_of(self, result: CaseResult) -> str | None:
        handle = (result.deployment or {}).get("handle") or {}
        if self.project:
            return self.project
        if handle.get("project"):
            return str(handle["project"])
        match = _MODEL_KEY.match(str((result.case.get("model") or {}).get("source", "")))
        return match.group(1) if match else None

    def _run_of(self, result: CaseResult, project: str | None) -> Any | None:
        if self.run is not None and not isinstance(self.run, str):
            return self.run
        run_id = self.run
        if run_id is None:
            deployment = result.deployment or {}
            if deployment.get("provider") != "digitalhub":
                return None
            run_id = (deployment.get("handle") or {}).get("run_id")
        if not run_id:
            return None
        return self.sdk.get_run(str(run_id), project=project)

    def _model_of(self, result: CaseResult) -> str | None:
        if self.model:
            return self.model
        source = str((result.case.get("model") or {}).get("source", ""))
        return source if _MODEL_KEY.match(source) else None

    def _channel(self, name: str, action: Any) -> None:
        try:
            self.last[name] = str(action())
        except Exception as exc:  # noqa: BLE001 - each channel fails alone; the file store keeps the result
            self.last[name] = f"failed: {type(exc).__name__}: {exc}"
            logger.warning("digitalhub sink: %s failed: %s", name, exc)

    # ------------------------------------------------------------------

    def write(self, result: CaseResult) -> None:
        """Write one case result; a failure is logged and never raised."""
        self.last = {}
        project = self._project_of(result)
        if project is None:
            self.last["all"] = "skipped: no DigitalHub project for this result"
            logger.warning("digitalhub sink: no project for case %s; nothing written", result.case_id)
            return
        metrics = scalar_metrics(result) if result.status == "ok" else {}

        if self.write_artifact:
            self._channel("artifact", lambda: self._log_artifact(result, project))
        if self.write_run_metrics:
            self._channel("run_metrics", lambda: self._log_run_metrics(result, project, metrics))
        if self.write_model_metrics:
            self._channel("model_metrics", lambda: self._log_model_metrics(result, metrics))

    def _log_artifact(self, result: CaseResult, project: str) -> str:
        name = metric_key(self.artifact_name.format(campaign=result.campaign, case_id=result.case_id))
        labels = [
            f"{LABEL_TOOL}={TOOL_NAME}",
            f"{LABEL_CAMPAIGN}={result.campaign}",
            f"{LABEL_CASE}={result.case_id}",
            f"task-benchmark/status={result.status}",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / f"{name}.json"
            path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
            artifact = self.sdk.log_artifact(
                project=project,
                source=str(path),
                name=name,
                labels=labels,
                description=f"task-benchmark result of case {result.case_id} ({result.status})",
            )
        return str(getattr(artifact, "key", name))

    def _log_run_metrics(self, result: CaseResult, project: str, metrics: Mapping[str, float]) -> str:
        if not metrics:
            return f"skipped: status {result.status}" if result.status != "ok" else "skipped: no scalar metrics"
        run = self._run_of(result, project)
        if run is None:
            return "skipped: no run (not a DigitalHub deployment and no 'run' option)"
        run.log_metrics(dict(metrics), overwrite=True)
        return f"{len(metrics)} metrics on run {run.id}"

    def _log_model_metrics(self, result: CaseResult, metrics: Mapping[str, float]) -> str:
        if not metrics:
            return f"skipped: status {result.status}" if result.status != "ok" else "skipped: no scalar metrics"
        key = self._model_of(result)
        if key is None:
            return "skipped: the model source is not a store:// model"
        target = result.case.get("target") or {}
        runtime = (result.case.get("runtime") or {}).get("name", "")
        keyed = {
            metric_key(self.model_key.format(profile=target.get("profile", ""), runtime=runtime, name=name)): value
            for name, value in metrics.items()
        }
        model = self.sdk.get_model(key)
        model.log_metrics(keyed, overwrite=True)
        return f"{len(keyed)} metrics on model {key}"
