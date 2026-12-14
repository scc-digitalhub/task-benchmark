# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""BenchmarkManager of the new contract: phases, load, errors, metrics (M1, M2)."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import pytest

from fakes import FakeInvoker, FakeLoader, FakeMetricsManager, FakeService
from task_benchmark.benchmark_manager import BenchmarkManager, BenchmarkPhaseError
from task_benchmark.core.data_loader import DatasetInfo, Sample
from task_benchmark.core.evaluator import Evaluator, MetricValue
from task_benchmark.core.load import LoadConfig
from task_benchmark.core.metrics_manager import MetricRequest
from task_benchmark.core.task import TaskMismatchError, get_task
from task_benchmark.impl.evaluator.top_k import TopKEvaluator

TASK = get_task("image-classification")


def _manager(service: FakeService | None = None, *, n: int = 10, load: LoadConfig | None = None,
             evaluators: list[Evaluator] | None = None, **kwargs: Any) -> tuple[BenchmarkManager, FakeInvoker]:
    loader = FakeLoader("fake", n=n)
    invoker = FakeInvoker(service or FakeService())
    evaluators = evaluators if evaluators is not None else [TopKEvaluator(dataset=loader.info)]
    return BenchmarkManager(TASK, loader, invoker, evaluators, load=load or LoadConfig(), **kwargs), invoker


def test_sequential_run_scores_every_sample_once() -> None:
    manager, invoker = _manager(FakeService(wrong_every=5), n=10)
    result = manager.run()
    assert invoker.ready_calls == 1
    assert result.requests == 10 and result.scored_samples == 10
    assert result.quality["top1_accuracy"].value == pytest.approx(0.8)  # inputs 0 and 5 are wrong
    assert result.latency["request"].count == 10
    assert set(result.latency) == {"request", "preprocess", "postprocess", "end_to_end"}
    assert result.time_per_unit["unit"] == "s/image"
    assert result.work_rate["value"] == pytest.approx(result.throughput)
    assert result.adapter_level == "tensor"


def test_warmup_requests_are_excluded() -> None:
    service = FakeService()
    manager, _ = _manager(service, n=4, load=LoadConfig(warmup=3))
    result = manager.run()
    assert service.calls == 7
    assert result.requests == 4 and result.latency["request"].count == 4
    assert result.first_request_s is not None


def test_failed_samples_are_recorded_not_raised() -> None:
    manager, _ = _manager(FakeService(fail_ids=(2, 7)), n=10)
    result = manager.run()
    assert result.scored_samples == 8 and result.latency["request"].count == 8
    assert result.error_rate == pytest.approx(0.2)
    assert {e.sample_id for e in result.errors} == {"s2", "s7"}
    assert result.errors[0].error == "ValueError"
    assert result.quality["top1_accuracy"].n == 8
    assert not result.aborted


def test_dead_service_stops_after_the_minimum_number_of_requests() -> None:
    service = FakeService(dead=True)
    manager, _ = _manager(service, n=100, load=LoadConfig(min_requests_before_abort=20, max_error_rate=0.5))
    result = manager.run()
    assert service.calls == 20
    assert result.aborted and "error rate" in (result.abort_reason or "")


def test_concurrent_pattern_measures_device_throughput() -> None:
    service = FakeService(delay=0.01)
    manager, _ = _manager(service, n=80, load=LoadConfig(pattern="concurrent", concurrency=4))
    result = manager.run()
    assert service.max_active == 4
    assert result.concurrency == 4
    # about 400 requests per second; generous bounds for slow CI machines
    assert 150 < result.throughput < 450
    assert result.work_rate["value"] == pytest.approx(result.throughput)
    assert result.scored_samples == 80


def test_min_duration_repeats_the_dataset_but_scores_the_first_pass() -> None:
    manager, _ = _manager(FakeService(delay=0.002), n=5, load=LoadConfig(min_duration_s=0.08))
    result = manager.run()
    assert result.requests > 5
    assert result.scored_samples == 5
    assert result.rounds[0].passes > 1


class SlowEvaluator(Evaluator[Any, Any]):
    tasks = frozenset({"image-classification"})

    def update(self, sample: Sample, prediction: Any) -> None:
        time.sleep(0.01)

    def compute(self) -> Mapping[str, MetricValue]:
        return {"slow": MetricValue(1.0, 1)}


def test_deferred_scoring_keeps_evaluator_cost_out_of_the_window() -> None:
    fast, _ = _manager(n=20, evaluators=[])
    slow, _ = _manager(n=20, evaluators=[SlowEvaluator(dataset=DatasetInfo(id="x"))])
    fast_result, slow_result = fast.run(), slow.run()
    window = slow_result.rounds[0].window
    assert window[1] - window[0] < 0.1  # 20 x 10 ms of scoring would be 0.2 s
    assert slow_result.quality["slow"].value == 1.0
    assert fast_result.requests == slow_result.requests


def test_repeats_give_rounds_and_spread() -> None:
    sleeps: list[float] = []
    manager, _ = _manager(n=5, load=LoadConfig(repeats=3, cooldown_s=1.5), sleep=sleeps.append,
                          metrics_managers=[FakeMetricsManager()], metrics=[MetricRequest.parse("cpu")])
    result = manager.run()
    assert len(result.rounds) == 3 and sleeps == [1.5, 1.5]
    assert result.requests == 15 and result.scored_samples == 5
    assert {"request_mean", "throughput", "metric:cpu"} <= set(result.spread)


def test_runtime_metrics_from_two_sources_fail_alone() -> None:
    working = FakeMetricsManager(value=2.0)
    working.name = "good"
    failing = FakeMetricsManager(fail=True)
    failing.name = "bad"
    custom = MetricRequest.parse({"name": "inference_queue", "query": "queue{}", "unit": "requests", "manager": "good"})
    manager, _ = _manager(
        n=5,
        metrics_managers=[failing, working],
        metrics=[MetricRequest.parse({"name": "cpu", "manager": "bad"}), MetricRequest.parse("memory"), custom],
    )
    result = manager.run()
    by_name = {m.name: m for m in result.runtime_metrics}
    assert by_name["cpu"].status == "failed" and "401" in (by_name["cpu"].reason or "")
    assert by_name["inference_queue"].status == "ok" and by_name["inference_queue"].source == "good"
    # A request without a manager goes to the first that supports it: here the failing one.
    assert by_name["memory"].source == "bad" and by_name["memory"].status == "failed"
    assert working.started and working.stopped and failing.stopped


def test_two_labelled_series_give_two_entries_and_energy_is_derived() -> None:
    managers = [FakeMetricsManager(series_per_metric=2, value=5.0)]
    power = MetricRequest.parse({"name": "power", "derive": ["energy", "energy_per_request"]})
    manager, _ = _manager(n=5, metrics_managers=managers, metrics=[power],
                          load=LoadConfig(idle_baseline_s=0.01))
    result = manager.run()
    entries = [m for m in result.runtime_metrics if m.name == "power"]
    assert len(entries) == 2 and {m.labels["gpu"] for m in entries} == {"0", "1"}
    assert entries[0].baseline == {"avg": pytest.approx(5.0)}
    energy = [m for m in result.runtime_metrics if m.name == "energy"]
    assert energy and energy[0].unit == "J" and energy[0].summary["value"] >= 0
    assert any(m.name == "energy_per_request" for m in result.runtime_metrics)


def test_unsupported_metric_is_reported_as_failed() -> None:
    manager, _ = _manager(n=3, metrics=[MetricRequest.parse("gpu_utilization")])
    result = manager.run()
    assert result.runtime_metrics[0].status == "failed"


def test_mismatched_components_are_rejected_at_construction() -> None:
    class AudioEvaluator(SlowEvaluator):
        tasks = frozenset({"automatic-speech-recognition"})

    with pytest.raises(TaskMismatchError):
        _manager(evaluators=[AudioEvaluator(dataset=DatasetInfo(id="x"))])


def test_label_space_mismatch_fails_the_ready_phase() -> None:
    loader = FakeLoader("fake", label_space="imagenet-1k")
    invoker = FakeInvoker()
    invoker.label_space = "cifar-10"  # type: ignore[attr-defined]
    manager = BenchmarkManager(TASK, loader, invoker, [])
    with pytest.raises(BenchmarkPhaseError) as error:
        manager.run()
    assert error.value.phase == "ready"
