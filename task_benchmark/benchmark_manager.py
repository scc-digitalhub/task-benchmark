# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""BenchmarkManager: orchestrates one benchmark (design section 5.6).

The manager runs seven phases in order: ready, baseline, warm-up, measure,
collect, score and summarise. Measure and collect form a round; with
``repeats`` above 1 they run again on the same service.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from task_benchmark.core.data_loader import DataLoader, Sample
from task_benchmark.core.evaluator import Evaluator, MetricValue
from task_benchmark.core.invoker import Invoker
from task_benchmark.core.load import LoadConfig
from task_benchmark.core.metrics_manager import (
    MetricRequest,
    MetricsCollector,
    MetricSeries,
    MetricsManager,
    TimeWindow,
    summarize,
)
from task_benchmark.core.result import (
    ErrorRecord,
    LatencyStats,
    RoundResult,
    RunResult,
    RuntimeMetric,
)
from task_benchmark.core.task import Task, TaskMismatchError, check_component

logger = logging.getLogger(__name__)

PHASES = ("ready", "baseline", "warmup", "measure", "collect", "score", "summarise")
MIN_METRIC_POINTS = 3


class BenchmarkPhaseError(RuntimeError):
    """A phase of the benchmark failed; ``phase`` names it."""

    def __init__(self, phase: str, cause: BaseException) -> None:
        super().__init__(f"{phase} phase failed: {type(cause).__name__}: {cause}")
        self.phase = phase
        self.cause = cause


@dataclass
class _Record:
    round: int
    pass_index: int
    sample_index: int
    timestamp: float
    timings: dict[str, float]
    work_units: float
    request_bytes: int | None
    response_bytes: int | None


@dataclass
class _Round:
    index: int
    window: TimeWindow
    records: list[_Record] = field(default_factory=list)
    errors: list[ErrorRecord] = field(default_factory=list)
    passes: int = 0
    aborted: bool = False
    abort_reason: str | None = None


class BenchmarkManager:
    """Measures one invoker against one dataset and returns a :class:`RunResult`.

    The manager knows nothing about platforms or deployments: it receives an
    invoker and metrics managers that are already connected.
    """

    def __init__(
        self,
        task: Task,
        loader: DataLoader,
        invoker: Invoker,
        evaluators: Sequence[Evaluator],
        *,
        metrics_managers: Sequence[MetricsManager] = (),
        metrics: Sequence[MetricRequest] = (),
        load: LoadConfig = LoadConfig(),
        ready_timeout_s: float = 300.0,
        keep_series: bool = False,
        clock: Callable[[], float] = time.time,
        perf_counter: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        check_component(loader, task.name, "Data loader")
        check_component(invoker, task.name, "Invoker")
        for evaluator in evaluators:
            check_component(evaluator, task.name, "Evaluator")
        self.task = task
        self.loader = loader
        self.invoker = invoker
        self.evaluators = list(evaluators)
        self.metrics_managers = list(metrics_managers)
        self.metrics = [MetricRequest.parse(m) for m in metrics]
        self.load = load
        self.ready_timeout_s = ready_timeout_s
        self.keep_series = keep_series
        self._clock = clock
        self._perf = perf_counter
        self._sleep = sleep
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> RunResult:
        collector = MetricsCollector(self.metrics_managers, self.metrics)
        warnings: list[str] = []
        try:
            self._phase("ready", self._ready, collector)
            baseline_window = self._phase("baseline", self._baseline)
            first_request_s = self._phase("warmup", self._warmup)
            kept: dict[int, tuple[Sample, Any]] = {}
            rounds: list[_Round] = []
            per_round_series: list[list[MetricSeries]] = []
            for index in range(self.load.repeats):
                if index > 0 and self.load.cooldown_s > 0:
                    self._sleep(self.load.cooldown_s)
                round_ = self._phase("measure", self._measure, index, kept)
                rounds.append(round_)
                per_round_series.append(self._phase("collect", collector.collect, round_.window))
                if round_.aborted:
                    break
            baseline_series = (
                self._phase("collect", collector.collect, baseline_window) if baseline_window is not None else []
            )
            quality = self._phase("score", self._score, kept, warnings)
            if first_request_s is None:
                first_request_s = self._first_measured(rounds)
            return self._phase(
                "summarise",
                self._summarise,
                rounds,
                quality,
                len(kept),
                per_round_series,
                baseline_series,
                first_request_s,
                warnings,
            )
        finally:
            collector.stop()

    # ------------------------------------------------------------------
    # Phases
    # ------------------------------------------------------------------

    def _phase(self, name: str, function: Callable[..., Any], *args: Any) -> Any:
        try:
            return function(*args)
        except BenchmarkPhaseError:
            raise
        except Exception as exc:
            raise BenchmarkPhaseError(name, exc) from exc

    def _ready(self, collector: MetricsCollector) -> None:
        self.loader.prepare()
        dataset_space = self.loader.info.label_space
        model_space = getattr(self.invoker, "label_space", None)
        if dataset_space and model_space and dataset_space != model_space:
            raise TaskMismatchError(
                f"Label space of the model '{model_space}' differs from the dataset's '{dataset_space}'"
            )
        self.invoker.ready(timeout=self.ready_timeout_s)
        collector.start()

    def _baseline(self) -> TimeWindow | None:
        if self.load.idle_baseline_s <= 0:
            return None
        start = self._clock()
        self._sleep(self.load.idle_baseline_s)
        return TimeWindow(start, self._clock())

    def _warmup(self) -> float | None:
        if self.load.warmup <= 0:
            return None
        first: float | None = None
        sent = 0
        while sent < self.load.warmup:
            progressed = False
            for sample in self.loader:
                progressed = True
                started = self._perf()
                try:
                    self.invoker.invoke(sample.input)
                except Exception as exc:  # noqa: BLE001 - warm-up results are discarded
                    logger.debug("Warm-up request for %s failed: %s", sample.id, exc)
                if first is None:
                    first = self._perf() - started
                sent += 1
                if sent >= self.load.warmup:
                    break
            if not progressed:
                raise ValueError("The dataset yielded no samples")
        return first

    def _items(self, start_perf: float, stop: threading.Event) -> Iterator[tuple[int, int, Sample]]:
        """Samples of consecutive passes until the round may end."""
        pass_index = 0
        min_duration = self.load.min_duration_s
        while True:
            count = 0
            for sample_index, sample in enumerate(self.loader):
                if stop.is_set():
                    return
                if pass_index > 0 and (min_duration is None or self._perf() - start_perf >= min_duration):
                    return
                yield pass_index, sample_index, sample
                count += 1
            if count == 0:
                if pass_index == 0:
                    raise ValueError("The dataset yielded no samples")
                return
            pass_index += 1
            if min_duration is None or self._perf() - start_perf >= min_duration:
                return

    def _measure(self, round_index: int, kept: dict[int, tuple[Sample, Any]]) -> _Round:
        stop = threading.Event()
        start_wall = self._clock()
        start_perf = self._perf()
        state = _Round(index=round_index, window=TimeWindow(start_wall, start_wall))
        items = self._items(start_perf, stop)
        inline = self.load.scoring == "inline"
        failure: list[BaseException] = []

        def next_item() -> tuple[int, int, Sample] | None:
            with self._lock:
                if failure:
                    return None
                try:
                    return next(items)
                except StopIteration:
                    return None
                except Exception as exc:  # noqa: BLE001 - a loader error ends the round
                    failure.append(exc)
                    stop.set()
                    return None

        def worker() -> None:
            while True:
                item = next_item()
                if item is None:
                    return
                pass_index, sample_index, sample = item
                timestamp = self._clock()
                try:
                    invocation = self.invoker.invoke(sample.input)
                except Exception as exc:  # noqa: BLE001 - failures are data
                    with self._lock:
                        state.errors.append(
                            ErrorRecord(sample.id, type(exc).__name__, str(exc)[:500], round_index)
                        )
                        state.passes = max(state.passes, pass_index + 1)
                        self._check_abort(state, stop)
                    continue
                timings = dict(invocation.timings)
                timings.setdefault("request", 0.0)
                timings["end_to_end"] = sum(
                    timings.get(key, 0.0) for key in ("preprocess", "request", "postprocess")
                )
                record = _Record(
                    round=round_index,
                    pass_index=pass_index,
                    sample_index=sample_index,
                    timestamp=timestamp,
                    timings=timings,
                    work_units=sample.work_units,
                    request_bytes=invocation.request_bytes,
                    response_bytes=invocation.response_bytes,
                )
                with self._lock:
                    state.records.append(record)
                    state.passes = max(state.passes, pass_index + 1)
                    scored = round_index == 0 and pass_index == 0
                    if scored:
                        kept[sample_index] = (sample, invocation.prediction)
                        if inline:
                            self._update_inline(sample, invocation.prediction)
                    self._check_abort(state, stop)

        if self.load.pattern == "sequential":
            worker()
        else:
            with ThreadPoolExecutor(max_workers=self.load.concurrency, thread_name_prefix="benchmark") as pool:
                futures = [pool.submit(worker) for _ in range(self.load.concurrency)]
                for future in futures:
                    future.result()
        if failure:
            raise failure[0]
        state.window = TimeWindow(start_wall, max(start_wall, self._clock()))
        return state

    def _check_abort(self, state: _Round, stop: threading.Event) -> None:
        done = len(state.records) + len(state.errors)
        if done < max(1, self.load.min_requests_before_abort) or not state.errors:
            return
        rate = len(state.errors) / done
        if rate > self.load.max_error_rate and not state.aborted:
            state.aborted = True
            state.abort_reason = (
                f"error rate {rate:.2f} above {self.load.max_error_rate:.2f} after {done} requests"
            )
            logger.warning("Stopping the round early: %s", state.abort_reason)
            stop.set()

    def _update_inline(self, sample: Sample, prediction: Any) -> None:
        for evaluator in self.evaluators:
            evaluator.update(sample, prediction)

    def _score(self, kept: dict[int, tuple[Sample, Any]], warnings: list[str]) -> dict[str, MetricValue]:
        if self.load.scoring == "deferred":
            failed: set[int] = set()
            for sample_index in sorted(kept):
                sample, prediction = kept[sample_index]
                for position, evaluator in enumerate(self.evaluators):
                    if position in failed:
                        continue
                    try:
                        evaluator.update(sample, prediction)
                    except Exception as exc:  # noqa: BLE001 - one evaluator fails alone
                        failed.add(position)
                        warnings.append(f"Evaluator {type(evaluator).__name__} failed: {exc}")
            evaluators = [e for i, e in enumerate(self.evaluators) if i not in failed]
        else:
            evaluators = self.evaluators
        quality: dict[str, MetricValue] = {}
        for evaluator in evaluators:
            try:
                quality.update(evaluator.compute())
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"Evaluator {type(evaluator).__name__} failed to compute: {exc}")
        return quality

    @staticmethod
    def _first_measured(rounds: Sequence[_Round]) -> float | None:
        for round_ in rounds:
            if round_.records:
                first = min(round_.records, key=lambda r: r.timestamp)
                return first.timings["end_to_end"]
        return None

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def _summarise(
        self,
        rounds: Sequence[_Round],
        quality: dict[str, MetricValue],
        scored_samples: int,
        per_round_series: Sequence[Sequence[MetricSeries]],
        baseline_series: Sequence[MetricSeries],
        first_request_s: float | None,
        warnings: list[str],
    ) -> RunResult:
        records = [r for round_ in rounds for r in round_.records]
        errors = [e for round_ in rounds for e in round_.errors]
        total_window = sum(round_.window.duration for round_ in rounds)
        completed = len(records)
        attempted = completed + len(errors)
        concurrency = self.load.concurrency if self.load.pattern == "concurrent" else 1

        latency = {
            phase: LatencyStats.from_values([r.timings[phase] for r in records if phase in r.timings])
            for phase in ("request", "preprocess", "postprocess", "end_to_end")
        }
        request_total = sum(r.timings["request"] for r in records)
        units_total = sum(r.work_units for r in records)
        unit = self.task.work_unit

        round_results = []
        for round_ in rounds:
            duration = round_.window.duration
            requests = [r.timings["request"] for r in round_.records]
            round_results.append(
                RoundResult(
                    index=round_.index,
                    window=(round_.window.start, round_.window.end),
                    requests=len(round_.records) + len(round_.errors),
                    errors=len(round_.errors),
                    request_mean=sum(requests) / len(requests) if requests else None,
                    throughput=len(round_.records) / duration if duration > 0 else 0.0,
                    work_rate=sum(r.work_units for r in round_.records) / duration if duration > 0 else 0.0,
                    passes=round_.passes,
                )
            )

        runtime, metric_spread = self._runtime_metrics(rounds, per_round_series, baseline_series, completed)
        spread: dict[str, dict[str, float]] = {}
        if len(round_results) > 1:
            means = [r.request_mean for r in round_results if r.request_mean is not None]
            if means:
                spread["request_mean"] = {"min": min(means), "max": max(means)}
            spread["throughput"] = {
                "min": min(r.throughput for r in round_results),
                "max": max(r.throughput for r in round_results),
            }
            spread.update(metric_spread)

        for metric in runtime:
            if metric.warning:
                warnings.append(f"{metric.name}: {metric.warning}")

        client_share = None
        if total_window > 0:
            client_share = max(0.0, min(1.0, 1.0 - request_total / (total_window * concurrency)))

        request_sizes = [r.request_bytes for r in records if r.request_bytes is not None]
        response_sizes = [r.response_bytes for r in records if r.response_bytes is not None]
        aborted = next((r for r in rounds if r.aborted), None)
        series = None
        if self.keep_series:
            series = {
                "request": [[r.timestamp, r.timings["request"]] for r in records],
                "end_to_end": [[r.timestamp, r.timings["end_to_end"]] for r in records],
            }

        evaluator_settings = self._evaluator_settings(warnings)
        return RunResult(
            task=self.task.name,
            requests=attempted,
            scored_samples=scored_samples,
            quality=quality,
            latency=latency,
            time_per_unit={
                "unit": f"s/{unit}",
                "value": request_total / units_total if units_total > 0 else None,
            },
            throughput=completed / total_window if total_window > 0 else 0.0,
            work_rate={
                "unit": f"{unit}/s",
                "value": units_total / total_window if total_window > 0 else 0.0,
            },
            client_share=client_share,
            errors=errors,
            error_rate=len(errors) / attempted if attempted else 0.0,
            rounds=round_results,
            spread=spread,
            runtime_metrics=runtime,
            first_request_s=first_request_s,
            adapter_level=getattr(self.invoker, "level", None),
            concurrency=concurrency,
            aborted=aborted is not None,
            abort_reason=aborted.abort_reason if aborted else None,
            request_bytes_mean=sum(request_sizes) / len(request_sizes) if request_sizes else None,
            response_bytes_mean=sum(response_sizes) / len(response_sizes) if response_sizes else None,
            warnings=tuple(warnings),
            series=series,
            evaluators=evaluator_settings,
        )

    def _evaluator_settings(self, warnings: list[str]) -> dict[str, dict[str, Any]]:
        settings: dict[str, dict[str, Any]] = {}
        for evaluator in self.evaluators:
            name = evaluator.name or type(evaluator).__name__
            try:
                settings[name] = dict(evaluator.settings())
            except Exception as exc:  # noqa: BLE001 - the metrics stay valid
                warnings.append(f"Evaluator {name} failed to report its settings: {exc}")
        return settings

    def _runtime_metrics(
        self,
        rounds: Sequence[_Round],
        per_round_series: Sequence[Sequence[MetricSeries]],
        baseline_series: Sequence[MetricSeries],
        completed: int,
    ) -> tuple[list[RuntimeMetric], dict[str, dict[str, float]]]:
        requests = {r.name: r for r in self.metrics}

        def key(series: MetricSeries) -> tuple[str, str, tuple[tuple[str, str], ...]]:
            return (series.name, series.source, tuple(sorted(series.labels.items())))

        groups: dict[tuple, list[tuple[int, MetricSeries]]] = {}
        for round_index, collected in enumerate(per_round_series):
            for series in collected:
                groups.setdefault(key(series), []).append((round_index, series))
        baselines = {key(s): s for s in baseline_series if s.status == "ok" and s.points}

        entries: list[RuntimeMetric] = []
        spread: dict[str, dict[str, float]] = {}
        for group_key, members in groups.items():
            name = group_key[0]
            request = requests.get(name)
            summaries = request.summary if request else ("avg", "peak")
            first = members[0][1]
            points = [p for _, s in members if s.status == "ok" for p in s.points]
            ok = [s for _, s in members if s.status == "ok"]
            if points:
                status = "ok"
                summary = summarize([v for _, v in points], summaries)
            elif ok and any(s.summary for s in ok):
                status = "ok"
                summary = dict(ok[-1].summary)
            else:
                status = "failed" if any(s.status == "failed" for _, s in members) else "empty"
                summary = {}
            reasons = [s.reason for _, s in members if s.reason]
            baseline = baselines.get(group_key)
            warning = None
            if status == "ok" and points and len(points) < MIN_METRIC_POINTS:
                warning = f"only {len(points)} points; averages are unreliable below {MIN_METRIC_POINTS}"
            label_text = ",".join(f"{k}={v}" for k, v in group_key[2])
            spread_name = f"metric:{name}" + (f"[{label_text}]" if label_text else "")
            round_avgs = [
                summarize([v for _, v in s.points], ("avg",))["avg"] for _, s in members if s.status == "ok" and s.points
            ]
            if len(round_avgs) > 1:
                spread[spread_name] = {"min": min(round_avgs), "max": max(round_avgs)}
            entries.append(
                RuntimeMetric(
                    name=name,
                    unit=first.unit,
                    scope=first.scope,
                    source=first.source,
                    status=status,  # type: ignore[arg-type]
                    labels=dict(first.labels),
                    points=len(points),
                    summary=summary,
                    baseline=summarize([v for _, v in baseline.points], ("avg",)) if baseline else None,
                    reason=reasons[-1] if status != "ok" and reasons else None,
                    clock_offset_s=first.clock_offset_s,
                    warning=warning,
                )
            )
            if request and request.derive and status == "ok":
                entries.extend(self._derived(request, members, rounds, completed))
        return entries, spread

    @staticmethod
    def _derived(
        request: MetricRequest,
        members: Sequence[tuple[int, MetricSeries]],
        rounds: Sequence[_Round],
        completed: int,
    ) -> list[RuntimeMetric]:
        """Energy is the integral of power over the measurement windows."""
        energy = 0.0
        for round_index, series in members:
            if series.status != "ok" or not series.points or round_index >= len(rounds):
                continue
            average = sum(v for _, v in series.points) / len(series.points)
            energy += average * rounds[round_index].window.duration
        first = members[0][1]
        entries = []
        if "energy" in request.derive:
            entries.append(
                RuntimeMetric(
                    name="energy", unit="J", scope=first.scope, source="derived", status="ok",
                    labels=dict(first.labels), summary={"value": energy},
                )
            )
        if "energy_per_request" in request.derive:
            entries.append(
                RuntimeMetric(
                    name="energy_per_request", unit="J", scope=first.scope, source="derived",
                    status="ok" if completed else "empty", labels=dict(first.labels),
                    summary={"value": energy / completed} if completed else {},
                )
            )
        return entries
