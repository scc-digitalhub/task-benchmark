# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Run one benchmark from Python, creating every component by name.

    python examples/local/run_case.py [--model microsoft/resnet-18] [--samples 50] [--output results]

Each component is created with ``task_benchmark.core.registry.create`` at the
moment its inputs exist (design section 9):

- provisioner, loader and evaluators before deployment;
- adapter, transport and metrics managers inside the deployment context.

The run result is written to <output>/example/run-<model>.json.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from task_benchmark.benchmark_manager import BenchmarkManager
from task_benchmark.core.deployment import ModelRef, Target
from task_benchmark.core.invoker import ComposedInvoker
from task_benchmark.core.load import LoadConfig
from task_benchmark.core.metrics_manager import MetricRequest
from task_benchmark.core.provisioner import deployment_labels
from task_benchmark.core.registry import create
from task_benchmark.core.result import json_safe
from task_benchmark.core.task import get_task

CAMPAIGN = "example"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="microsoft/resnet-18")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--dataset", default=".cache/imagenette160")
    parser.add_argument("--output", default="results", help="result directory")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    # The task is a registered object, not a class: it is looked up, not created.
    task = get_task("image-classification")
    parameters = task.resolve_parameters({"top_k": 5})

    # Provisioner: once per process.
    provisioner = create("provisioner", "local", device="cpu")

    # Loader and evaluators: before deployment, so a dataset problem is found first.
    loader = create(
        "data_loader",
        "imagenette160",
        for_task=task.name,
        source=args.dataset,
        split="val",
        max_samples=args.samples,
    )
    loader.prepare()
    evaluators = [create("evaluator", "top-k", for_task=task.name, dataset=loader.info, parameters=parameters)]

    model = ModelRef(name=args.model.split("/")[-1], source=args.model, task=task.name)
    target = Target(profile="local")
    prepared = provisioner.prepare(model, target)

    try:
        with provisioner.deploy(prepared, target, labels=deployment_labels(CAMPAIGN, model.name)) as deployment:
            # Adapter, transport and metrics managers: inside the deployment context.
            adapter = create(
                "model_adapter",
                "task-inference",
                for_task=task.name,
                task=task.name,
                parameters=parameters,
                label_space=loader.info.label_space,
            )
            transport = create("transport", "local-task-inference", deployment=deployment)
            invoker = ComposedInvoker(adapter, transport)
            metrics_managers = [create("metrics_manager", "local-process", deployment=deployment)]

            try:
                manager = BenchmarkManager(
                    task,
                    loader,
                    invoker,
                    evaluators,
                    metrics_managers=metrics_managers,
                    metrics=[MetricRequest.parse("cpu"), MetricRequest.parse("memory")],
                    load=LoadConfig(warmup=3),
                )
                run = manager.run()
            finally:
                invoker.close()
    finally:
        provisioner.close()

    output = Path(args.output) / CAMPAIGN
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"run-{model.name}.json"
    document = {"model": model.source, "dataset": loader.info.to_dict(), "run": run.to_dict()}
    path.write_text(json.dumps(json_safe(document), indent=2), encoding="utf-8")

    print(json.dumps(json_safe(run.to_dict()["quality"]), indent=2))
    if run.aborted:
        print(f"aborted: {run.abort_reason}")
    print(f"Result: {path.resolve()}")


if __name__ == "__main__":
    main()
