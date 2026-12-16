# task-benchmark

`task-benchmark` evaluates machine-learning models on hardware profiles. A
benchmark is defined by a **task**, such as image classification, so that
different models doing the same task are measured the same way: how good the
answers are, how fast they come, and what the service consumes.

The target design is in [docs/framework-design.md](docs/framework-design.md),
the milestones in [docs/roadmap.md](docs/roadmap.md), and the current
restructuring in [docs/restructuring-plan.md](docs/restructuring-plan.md).

## Quick start

```bash
pip install -e ".[test]"
task-benchmark run examples/local/image_classification.yaml
```

The example classifies 100 ImageNette images with `microsoft/resnet-18`, run in
process through [task-inference](https://github.com/scc-digitalhub/task-inference).
The dataset and the model are downloaded on first use. Results go to
`results/local-imagenette/`:

```text
campaign.json            spec snapshot, orchestrator handle, case index
cases/<case-id>.json     one result per case (json/result_schema.json)
reports/results.csv      one row per case
reports/model-<name>.json   input of the deployment indicator (json/model_schema.json)
reports/comparison.md    the same figures, for people
```

Running the spec again resumes: finished cases are not repeated. Other
commands: `task-benchmark cases <spec>` lists the cases and their status,
`report <spec>` rewrites the reports, `cleanup <spec>` stops services left by
interrupted cases. Use `--retry-failed`, `--no-resume`, `--case <id>` and
`--executor inline|subprocess` with `run`.

## Concepts

| Concept | Meaning |
| --- | --- |
| Task | Fixed input, reference and prediction types, default evaluators, primary metric |
| DataLoader | Prepares a dataset and yields `Sample`s carrying their ground truth |
| Invoker | One execution: a model adapter (request and prediction) plus a transport |
| Evaluator | Takes in predictions one by one, computes quality metrics at the end |
| MetricsManager | Runtime metrics of the measured service: CPU, memory, power, ... |
| Provisioner | Prepares, deploys and tears down a model on a target |
| Orchestrator | Runs the cases of a campaign: order, parallelism, device exclusivity |

A **case** is one model, served by one runtime, on one target, with one
dataset and one load setting. A **spec** file describes a campaign: every
combination of models, runtimes, targets and load settings is a case.

## Built-in components

| Kind | Names |
| --- | --- |
| Task | `image-classification`, `automatic-speech-recognition` (alias `text-transcription`) |
| Data loader | `imagenette160`, `cifar10` (from the Hugging Face cache), `image-folder`, `huggingface-asr` |
| Model adapter | `task-inference` (task level; resamples and chunks audio for speech recognition); `imagenet-224` (tensor level: resize, centre crop, `FP32 [1, 3, 224, 224]`) |
| Transport | `local-task-inference`, `open-inference-http`, `open-inference-grpc` (binary tensors) |
| Evaluator | `top-k` (`top1_accuracy`, `top5_accuracy`, `unmapped_label_rate`); `wer` (`wer`, `cer`, `mean_sample_wer`, substitution, deletion and insertion rates), with the text normalisation as an option |
| Metrics manager | `local-process`; `dhcore` (CPU, memory and network of a DigitalHub run, from Core's resource metrics); `prometheus` (any series, by PromQL templates; built-in `cpu`, `memory`, `network_rx`, `network_tx` on DigitalHub) |
| Provisioner | `local`, `static`, `digitalhub-tvm` (build and compile once, serve with `tvm+serve`; access `direct`, `port-forward` with `dhcli`, `host-rewrite`, `in-cluster`) |
| Orchestrator | `local` |
| Sink | `file` (the campaign store); `digitalhub` (run metrics, result artifact, model metrics keyed by profile) |

Wherever a spec expects a name, an import path `package.module:Class` is
accepted too, so components outside this package need no registration.

## Running one case from Python

```python
from task_benchmark.core.deployment import Target
from task_benchmark.core.runner import BenchmarkCase, DatasetSpec, ModelSpec, RuntimeSpec, run_case

case = BenchmarkCase(
    campaign="example",
    task="image-classification",
    parameters={"top_k": 5},
    model=ModelSpec(name="resnet-18", source="microsoft/resnet-18", adapter="task-inference"),
    runtime=RuntimeSpec(name="transformers", provisioner="local"),
    target=Target(profile="local"),
    dataset=DatasetSpec(loader="imagenette160", source=".cache/imagenette160", split="val", max_samples=50),
)
result = run_case(case, case.runtime.create_provisioner())
print(result.status, result.run.quality["top1_accuracy"])
```

`run_case` never raises for a failed case: the result says which phase failed
and why, and the deployment is torn down on every exit.

## Previous interface

The previous contract (loader yielding `(id, data)`, invoker returning raw
output, per-sample evaluator) is kept for one release under
`task_benchmark.legacy`: `BenchmarkManager`, the old bases, the Hugging Face
and Open Inference invokers, the text-transcription components, and the
DigitalHub deploy and metrics managers. The examples under
`examples/image_classification`, `examples/text_transcription` and
`examples/tvm` still use it. For programmatic deployment of a service run
across multiple profiles with the previous interface, see
[docs/deploy-managers.md](docs/deploy-managers.md).

## License

Apache-2.0
