# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Run the benchmarks of a spec file from Python, creating every component by name.

    python examples/run_spec.py [<spec.yaml>]

for example examples/local/image_classification.yaml (the default),
examples/local/speech_recognition.yaml or examples/digitalhub/tvm_image_classification.yaml.

The same as examples/local/run_case.py, but names and options come from the spec file
instead of the command line: the spec is expanded into cases (one per model,
runtime, target and load) and, for each case, every component is created with
``task_benchmark.core.registry.create`` (design section 9).

Each run result is written to <output.dir>/<spec name>/run-<model>-<runtime>-<target>.json,
and to the extra sinks of output.sinks in the spec (for example digitalhub).
For the full campaign flow (case identifiers, resume, reports) use instead:

    task-benchmark run examples/local/image_classification.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from task_benchmark.benchmark_manager import BenchmarkManager
from task_benchmark.core.invoker import ComposedInvoker
from task_benchmark.core.matrix import expand
from task_benchmark.core.metrics_manager import MetricRequest
from task_benchmark.core.provisioner import deployment_labels
from task_benchmark.core.registry import DEFAULT_TRANSPORTS, create
from task_benchmark.core.result import CaseResult, RunResult, json_safe
from task_benchmark.core.runner import DEFAULT_METRICS, BenchmarkCase, ComponentRef, environment
from task_benchmark.core.spec import BenchmarkSpec
from task_benchmark.core.store import Sinks
from task_benchmark.core.task import get_task

DEFAULT_SPEC = Path(__file__).parent / "local" / "image_classification.yaml"


def run_one(case: BenchmarkCase, keep_series: bool = False) -> tuple[RunResult, dict]:
    """Create the components of one case and run its benchmark; return the run and the deployment."""
    task = get_task(case.task)
    parameters = task.resolve_parameters(case.parameters)

    # Provisioner: from the runtime of the case (runtimes.<name> in the spec).
    provisioner = create("provisioner", case.runtime.provisioner, **dict(case.runtime.options))

    # Loader and evaluators: before deployment (dataset and evaluators in the spec).
    ds = case.dataset
    loader = create(
        "data_loader",
        ds.loader,
        for_task=task.name,
        source=ds.source,
        split=ds.split,
        max_samples=ds.max_samples,
        seed=ds.seed,
        **dict(ds.options),
    )
    loader.prepare()
    evaluator_refs = case.evaluators or [ComponentRef(name) for name in task.default_evaluators]
    evaluators = [
        create("evaluator", ref.name, for_task=task.name, dataset=loader.info, parameters=parameters, **dict(ref.options))
        for ref in evaluator_refs
    ]

    model = case.model
    prepared = provisioner.prepare(case.model_ref(), case.target)

    try:
        labels = deployment_labels(case.campaign, case.case_id)
        with provisioner.deploy(prepared, case.target, labels=labels) as deployment:
            # Invoker: a whole invoker, or an adapter plus a transport (models[] in the spec).
            if model.invoker is not None:
                invoker = create(
                    "invoker",
                    model.invoker,
                    for_task=task.name,
                    deployment=deployment,
                    task=task.name,
                    parameters=parameters,
                    **dict(model.invoker_options),
                )
            else:
                adapter_options = dict(model.adapter_options)
                adapter_options.setdefault("label_space", loader.info.label_space)
                adapter = create(
                    "model_adapter",
                    model.adapter,
                    for_task=task.name,
                    task=task.name,
                    parameters=parameters,
                    **adapter_options,
                )
                transport_options = dict(model.transport_options)
                transport_options.setdefault("timeout", case.load.request_timeout_s)
                transport = create(
                    "transport",
                    model.transport or DEFAULT_TRANSPORTS[deployment.protocol],
                    deployment=deployment,
                    **transport_options,
                )
                invoker = ComposedInvoker(adapter, transport)

            # Metrics managers: those named in the spec, plus the provisioner default.
            metrics_managers = [
                create("metrics_manager", ref.name, deployment=deployment, **dict(ref.options))
                for ref in case.metrics_managers
            ]
            default_manager = provisioner.metrics_manager(deployment)
            if default_manager is not None:
                metrics_managers.append(default_manager)
            metrics = case.metrics or [MetricRequest.parse(name) for name in DEFAULT_METRICS]

            try:
                manager = BenchmarkManager(
                    task,
                    loader,
                    invoker,
                    evaluators,
                    metrics_managers=metrics_managers,
                    metrics=metrics,
                    load=case.load,
                    keep_series=keep_series,
                )
                return manager.run(), deployment.to_dict()
            finally:
                invoker.close()
    finally:
        provisioner.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("spec", nargs="?", default=str(DEFAULT_SPEC), help="benchmark spec file (YAML)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    spec = BenchmarkSpec.load_file(args.spec)
    cases = expand(spec)
    output = Path(spec.output.dir) / spec.name
    output.mkdir(parents=True, exist_ok=True)
    sinks = Sinks(spec.output.sinks)
    print(f"Spec '{spec.name}': {len(cases)} case(s)")

    for case in cases:
        label = f"{case.model.name}-{case.runtime.name}-{case.target.profile}"
        print(f"\n== {label}")
        run, deployment = run_one(case, keep_series=spec.output.keep_series)

        path = output / f"run-{label}.json"
        document = {"case": case.to_dict(), "deployment": deployment, "run": run.to_dict()}
        path.write_text(json.dumps(json_safe(document), indent=2), encoding="utf-8")
        if sinks:
            # output.sinks in the spec, e.g. digitalhub: the result as the campaign flow writes it.
            sinks.write(
                CaseResult(
                    campaign=case.campaign,
                    case_id=case.case_id,
                    status="failed" if run.aborted else "ok",
                    reason=run.abort_reason,
                    case=case.to_dict(),
                    deployment=deployment,
                    run=run,
                    environment=environment(),
                )
            )

        print(json.dumps(json_safe(run.to_dict()["quality"]), indent=2))
        if run.aborted:
            print(f"aborted: {run.abort_reason}")
        print(f"Result: {path.resolve()}")


if __name__ == "__main__":
    main()
