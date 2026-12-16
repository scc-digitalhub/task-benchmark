# Restructuring plan: milestones M1 to M3

Status as of 2026-12-14, on the `edge-evolution` branch. This plan turns the
target design of [framework-design.md](framework-design.md) into code, up to
milestone M3 of [roadmap.md](roadmap.md). It follows the package layout of
section 12 of the design.

## 1. Scope

The first delivery builds the whole `core` package and the generic
implementation classes, with one complete local path:

| Component | First implementation | Registry name |
| --- | --- | --- |
| Task | `image-classification`; `automatic-speech-recognition` (alias `text-transcription`) | `image-classification`, `automatic-speech-recognition` |
| Data loader | ImageNette 160 px and CIFAR-10, seeded and class-stratified; Hugging Face speech datasets | `imagenette160`, `cifar10`, `huggingface-asr` |
| Model adapter | Task-level adapter built on `task-inference` schemas; tensor-level adapter for ImageNet classifiers | `task-inference`, `imagenet-224` |
| Transport | In-process `task-inference` task; Open Inference v2 over HTTP and gRPC | `local-task-inference`, `open-inference-http`, `open-inference-grpc` |
| Evaluator | `top-k`, primary metric `top1_accuracy`; `wer`, primary metric `wer`, normalisation as an option | `top-k`, `wer` |
| Metrics manager | Local process, sampled with `psutil` | `local-process` |
| Provisioner | Local, loads a `task-inference` task in process; a fixed URL; TVM in DigitalHub | `local`, `static`, `digitalhub-tvm` |
| Orchestrator | Built-in scheduler with subprocess or in-process executor | `local` |

Generic classes that cost little and make the path usable beyond a laptop are
also delivered: an `image-folder` loader base, an Open Inference HTTP
transport, and the `static` provisioner for an existing endpoint.

Out of scope for this delivery, and listed in section 6: the DigitalHub and
TVM provisioners, the `dhcore` and `prometheus` metrics managers, power
metering, and the platform orchestrators. The speech-recognition task was
added after the first delivery: see docs/text-transcription.md.

## 2. Package layout

```text
task_benchmark/
    benchmark_manager.py      # BenchmarkManager (new contract)
    cli.py                    # task-benchmark run | report | cleanup
    legacy/                   # previous contract, kept for one release (see below)
    core/
        task.py               # Task, parameters, compatibility, task lookup
        data_loader.py        # Sample, DatasetInfo, DataLoader, seeded order
        invoker.py            # Invocation, InferRequest, ModelAdapter, Transport, ComposedInvoker
        evaluator.py          # MetricSpec, MetricValue, Evaluator, Wilson interval
        metrics_manager.py    # MetricRequest, MetricSeries, MetricsManager, routing, derived metrics
        load.py               # LoadConfig
        result.py             # LatencyStats, RoundResult, RunResult, CaseResult
        labels.py             # LabelSpace, ScoredLabel, label-space lookup
        label_spaces/         # imagenet-1k.json
        deployment.py         # Target, ModelRef, PreparedModel, Deployment
        provisioner.py        # Provisioner, labels for teardown sweeps
        runner.py             # BenchmarkCase, run_case
        registry.py           # create components by name or import path
        spec.py               # BenchmarkSpec and validation with field paths
        matrix.py             # matrix expansion, case identifiers
        plan.py               # Preparation, CampaignPlan
        orchestrator.py       # Orchestrator, CampaignHandle, CampaignStatus
        scheduler.py          # built-in scheduler: device locks, preparations, parallel limit
        executor.py           # Executor, in-process and subprocess executors
        store.py              # result store and file sink, resume
        report.py             # results.csv, model-<name>.json, comparison.md
        cluster.py            # cluster.json check and name translation
    impl/
        tasks/                # image_classification.py, types.py
        data_loader/          # image_folder.py, imagenette160.py, cifar10.py
        invoker/              # task_inference.py, local.py, open_inference_http.py, oip.py
        evaluator/            # top_k.py
        metrics_manager/      # local_process.py
        provisioner/          # local.py, static.py
        orchestrator/         # local.py
```

Everything of the previous contract moves to `task_benchmark/legacy/`, with
the same subfolders it had under `impl/`, and stays there for one release
(roadmap X5). `task_benchmark/impl/` holds only implementations of the new
contract. The legacy examples, tests and component pages under `docs/` import
from the new paths.

```text
task_benchmark/legacy/
    benchmark_manager.py      # previous BenchmarkManager
    abstract/                 # AudioSample
    data_loader/              # DataLoader base; image_classification/ (huggingface, imagenet10,
                              #   imagenette160, local_store); text_transcription/
    deploy_manager/           # DHCoreDeployManager (dh_core)
    evaluator/                # Evaluator base; image_classification/top1; text_transcription/ (WER)
    invoker/                  # Invoker base; image_classification/ (huggingface, open_inference);
                              #   open_inference/; text_transcription/
    metrics_manager/          # MetricsManager base, DHCoreMetricsManager, MockupMetricsManager
```

## 3. Work items

The identifiers are those of the roadmap. "Done" states what this delivery
contains; "Later" states what is left.

### M1. Measurement validity

| Item | Done | Later |
| --- | --- | --- |
| M1.1 Seeded, class-balanced sampling | `seeded_order` in `core/data_loader.py`; every loader takes `seed`; ImageNette is stratified | Hugging Face loaders |
| M1.2 Split timing, warm-up, percentiles | `ComposedInvoker` times preprocess, request, postprocess; `ready` binds metadata before the first timed call; warm-up excluded | — |
| M1.3 Efficient HTTP transport | One kept-alive connection, timeout, optional auth header | Binary tensor extension (open question on TVM) |
| M1.4 gRPC metadata | `open-inference-grpc` reads the metadata message and normalises shapes to integers; tested against an in-process gRPC server | A run against a real gRPC endpoint |
| M1.5, M1.6 Project-aware metrics, window resolution | Contract: per-metric status, point counts, warning below three points; `dhcore` reads the project and run from the deployment, polls until a point after the window end, corrects the clock offset | — |
| M1.7 Per-sample errors | Errors recorded per sample; early stop above `max_error_rate` | — |
| M1.8, M1.9, M1.11 TVM teardown, testbed URL, portability | — | Replaced by the DigitalHub provisioners |
| M1.10 Schema-valid results | `json/result_schema.json`, version 2 | — |

### M2. Core contracts

| Item | Done |
| --- | --- |
| M2.1 Layout | `core/` holds every contract; `impl/` holds implementations |
| M2.2 `Sample`, re-iterable loader | Same constructor shape for every loader; `info`; fresh iterator each time |
| M2.3 Accumulating evaluator | `update` and `compute`; `top-k` keeps counters only |
| M2.4 Adapter and transport | `ModelAdapter`, `Transport`, `ComposedInvoker`; label spaces; parameters sent with each request |
| M2.5 Task | `Task`, variants, aliases, compatibility checks at construction |
| M2.6 Manager owns the run | Seven phases; deferred scoring of the first pass; throughput and work rate on the wall clock |
| M2.7 Result model | `RunResult`, `CaseResult`, versioned schema |
| M2.8 Load patterns | `sequential` and `concurrent`, sample count or minimum duration |
| M2.10 Open-ended runtime metrics | Requests by name, well-known names, routing, labelled series, per-metric failure |
| M2.11 Repeats and intervals | Rounds, cooldown, spread, Wilson 95% interval |
| M2.9 Examples and docs | New local example; old examples moved to the legacy manager |

### M3. Provisioning and lifecycle

| Item | Done | Later |
| --- | --- | --- |
| M3.1 `Deployment` | `core/deployment.py` | — |
| M3.2 `Provisioner` | `prepare`, `deploy` as context manager, `metrics_manager`, `sweep` | — |
| M3.3 Static and local provisioners, `local-process` | All three | — |
| M3.4 DigitalHub provisioner | — | Section 6 |
| M3.5 TVM preparation | `digitalhub-tvm`: build and compile in `prepare`, reused by labels on the published `tvm-ir` and `tvm-so` models; `tvm+serve` in `deploy`, stopped on exit | `deployTVM` stays in `legacy/` |
| M3.6 `dhcore` bound to a deployment | `impl/metrics_manager/dhcore.py`: credentials from the SDK, one token refresh on 401; default manager of `digitalhub-tvm` | — |
| M3.7 Case runner | `run_case` with lifecycle timings; never raises | — |
| M3.8 Lifecycle tests | A fake provisioner failing in every phase | — |
| M3.9 Prometheus | `impl/metrics_manager/prometheus.py`: PromQL templates with `$name`, discovery of namespace, pod and node, built-in `cpu`, `memory`, `network_rx`, `network_tx` (series sets `kubernetes` and `dhcore`, copies merged), counters differentiated between their updates inside the window, clock offset from `time()`, credentials by reference; run against the testbed Prometheus through Grafana | — |
| M3.10 Power and energy | Derived `energy` and `energy_per_request`, idle baseline | Meter and Prometheus source |
| M3.11 Orphan sweep | Labels on every deployment, `sweep` in the contract, `cleanup` command; `digitalhub-tvm` sweeps its serve runs | `digitalhub` provisioner |

### M4 parts needed by the local orchestrator

The `local` orchestrator needs a spec, cases and a plan, so these parts of M4
are delivered in a first version: registry (M4.1), spec (M4.2), matrix and
case identifiers (M4.3), plan, orchestrator interface and local scheduler
(M4.4), result store and resume (M4.5), results table and `model.json`
(M4.6, M4.9), cluster check (M4.8) and the command line (M4.7).

## 4. How the local path works

```text
task-benchmark run examples/local/image_classification.yaml
    BenchmarkSpec.load      -> validated spec
    expand(spec)            -> resolved BenchmarkCase list, stable case_id
    build_plan              -> CampaignPlan (only cases without an ok result)
    LocalOrchestrator.submit
        Scheduler: one prepare per model/runtime/arch, device lock per profile
        Executor (subprocess): run_case(case, LocalProvisioner)
            loader.prepare()                     ImageNette160
            provisioner.prepare / deploy         task_inference.create_task(...)
            ComposedInvoker(TaskInferenceAdapter, LocalTaskInferenceTransport)
            BenchmarkManager.run()               top-k, local-process
        ResultStore.write(CaseResult)
    reports: results.csv, model-<name>.json, comparison.md
```

The adapter builds requests with `ImageClassificationInput` and parses
responses with `ImageClassificationOutput` from `task-inference`, so the same
adapter serves an in-process task and a remote `task-inference` service. The
`local` provisioner runs a model with `task_inference.create_task(backend,
task, model)`. Label text returned by the model is resolved to indices of the
`imagenet-1k` label space; unresolved labels show in `unmapped_label_rate`.

## 5. Checks

- Unit tests for every core module and implementation, without network or
  models: fake transports, fake provisioners and synthetic images.
- Lifecycle tests (M3.8): failure in dataset preparation, model preparation,
  deploy, readiness, measurement and collection; teardown runs in every case.
- An orchestrator contract test: each case once, no overlap on one device,
  one preparation per key, failures do not stop the plan.
- An end-to-end run of the example spec with a small Hugging Face model on
  ImageNette, which needs network for the first download.

Status on 2026-12-14: the new tests pass (58), and the legacy suite is
unchanged (the 7 failures of the TVM example and the testbed URL, M1.9, were
already there). The example spec ran end to end with `microsoft/resnet-18`
on 100 images and 2 rounds: top-1 accuracy 0.65 (Wilson interval 0.55 to
0.74), top-5 0.84, no unmapped labels, mean request time 45 ms, 19 CPU and
memory points per metric; the result validates against
`json/result_schema.json`.

Risk: `task-inference` 0.1.1b1 pins `transformers==4.42.1` for its
Transformers backend. The run above used `transformers` 5.21 without problems,
but the pin should be relaxed upstream or matched here.

## 6. Next steps

Done since the first delivery: speech recognition (M7.10), the gRPC transport
(M1.4), the TVM provisioner (M3.5) with its sweep (M3.11). The access
strategies of section 10.3 of the design are in
`impl/provisioner/digitalhub_common.py`, ready for the provisioner of item 1.

1. **DigitalHub provisioner (M3.4).** Copy an existing serve run per target
   profile with campaign and case labels, wait with `run.wait(timeout=...)`,
   yield a `Deployment` with project and run identifier, stop the run on exit.
   Reuse `EndpointAccess` and the run helpers of `digitalhub_common.py`.
2. ~~**`dhcore` metrics manager (M3.6, M1.5, M1.6).**~~ Done, together
   with the `digitalhub` sink (M5.4): `output.sinks` are now created and
   written by the CLI and by `examples/run_spec.py`.
3. ~~**Prometheus metrics manager (M3.9).**~~ Done, and run against the
   testbed Prometheus through Grafana. Power from meters (M3.10) needs a
   meter whose readings reach Prometheus; it is then a `queries.power` entry.
4. **Binary tensor extension for HTTP (M1.3)**, once the TVM serve runtime is
   known to support it; gRPC already sends tensors in binary form.
5. Port the remaining legacy components and remove `task_benchmark/legacy/`
   after one release (X5).
