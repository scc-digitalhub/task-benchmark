# task-benchmark roadmap

Status as of 2026-12-08, based on the `edge` branch at commit `e7e9918`.
The target architecture these milestones build towards is described in
[framework-design.md](framework-design.md). Two proposed extensions have their
own documents and high-level roadmaps: the
[deployment indicator](deployment-indicator-design.md) and the
[DigitalHub extension](platform-extension-design.md).

## Summary

The work is seven milestones: first make today's measurements trustworthy, then
reshape the framework so many models and hardware profiles are benchmarked from
one spec, from a laptop or inside DigitalHub. A seventh milestone widens the
framework from two tasks to eleven.

Until M1 is done, existing results should not be used to compare profiles:
accuracy is measured on a single class and the latency figure is dominated by
client-side costs.

Each subtask states the problem, the change, where it lands in the code, and a
check that shows it is done. Sizes are rough estimates: S is up to a day, M a
few days, L a week or more. No dates are set; the order follows the
dependencies shown below.

## Milestone overview

```mermaid
flowchart TD
    M1["M1 Measurement validity<br/>Fix sampling, timing, metrics and leaks<br/>Gate: valid result file, no leaked runs"]
    M2["M2 Core contracts<br/>Task, Sample, evaluator, adapter, result model<br/>Gate: both tasks run via the manager alone"]
    M3["M3 Provisioning and lifecycle<br/>Deployment object, provisioner, case runner<br/>Gate: any failure leaves no service running"]
    M4["M4 Spec and matrix runner<br/>One spec file, many models and profiles<br/>Gate: resumable campaign emits model.json"]
    M5["M5 Benchmark inside DigitalHub<br/>A case runs as a platform job<br/>Gate: result logged as metrics and artifact"]
    M6["M6 Platform orchestration and handoff<br/>Whole matrix through jobs, Hydra or Hera<br/>Gate: model.json reaches the indicator"]
    M7["M7 Task catalogue<br/>Image and audio tasks with metrics<br/>Gate: every task runs on a reference server"]
    M1 --> M2 --> M3
    M2 --> M7
    M3 --> M4
    M3 --> M5
    M4 --> M6
    M5 --> M6
```

M1 to M3 run in sequence. M4 and M5 both build on M3 and can be staffed in
parallel; M6 needs both. M7 depends only on M2 and can run alongside M3 to M6.
The cross-cutting tasks (README, CI, integration
tests, hygiene, versioning) run alongside every milestone.

## M1. Measurement validity

M1 fixes the defects that make current numbers unreliable, without changing any
public interface. It is done when a TVM benchmark on both testbed profiles
yields a schema-valid file with balanced samples, split latency percentiles and
resource metrics, and an induced failure leaves no service running.

### M1.1 Seeded, class-balanced sampling (S)

The ImageNette160 and ImageNet10 loaders list samples class by class, and
`max_samples` cuts from the front. With the default of 150, every image belongs
to the first class, so the reported accuracy is single-class recall.

Add a `seed` option to the `DataLoader` base; there is no separate shuffle
switch. Folder-based loaders build the full index, then apply a seeded
permutation stratified by class before truncating. The Hugging Face loaders
call `dataset.shuffle(seed=...)`, with a buffer when streaming. The seed and
the sample count go into the result.

- **Where:** `impl/data_loader/data_loader.py`,
  `impl/data_loader/image_classification/*.py`,
  `impl/data_loader/text_transcription/huggingface.py`
- **Done when:** a test shows 150 ImageNette samples cover all 10 classes, and
  the same seed gives the same order.

### M1.2 Split and harden timing (M)

`inference_time` currently wraps the whole `invoke` call. It includes
client-side resize, payload encoding, the network round trip and, on the first
sample, a lazy metadata request.

Record preprocessing, request and postprocessing as separate series. Fetch
model metadata eagerly, before the first timed call. Add a configurable number
of warm-up requests that are excluded from statistics. Report count, mean, p50,
p95 and p99, and keep timestamps with sub-second precision.

- **Where:** `benchmark_manager.py`, `impl/invoker/open_inference/invoker.py`,
  `examples/tvm/benchmark_dh_tvm.py`
- **Done when:** a result holds `request_time` and `preprocess_time` with
  percentiles, and a test with a fake invoker proves warm-up calls are excluded.

### M1.3 Efficient HTTP transport (M)

Each request opens a new connection and sends about 150,000 floats as JSON text
for one 224×224 image. On fast devices this cost exceeds the model's own time.

Reuse one connection across requests. Send tensors with the Open Inference
binary data extension when the server supports it, and fall back to JSON
otherwise. Make the timeout configurable and allow an optional authorization
header.

- **Where:** `impl/invoker/open_inference/invoker.py`
- **Done when:** a test against a local server counts one connection for many
  requests, and the payload mode is recorded in the result.
- **Depends on:** the open question on binary support in the TVM serve runtime.

### M1.4 Fix the gRPC metadata call (S)

`get_model_metadata(name)` returns a protobuf message unless `as_json=True` is
passed, and the code then treats it as a dictionary. The unit test passes only
because its fake returns a dictionary.

Request JSON metadata, normalise shapes to integers, and make the test fake
return what the real client returns.

- **Where:** `impl/invoker/open_inference/invoker.py` (line 181),
  `tests/test_open_inference_invoker.py`
- **Done when:** one benchmark runs end to end over gRPC against a real Open
  Inference server.

### M1.5 Project-aware resource metrics (S)

The default metrics URL hardcodes the dev Core and the project `test-hf`, while
the TVM example deploys into `test-deploy`. A failed collection is only logged,
so the result silently lacks CPU and memory.

Remove the hardcoded default. Build the URL from the Core endpoint, the project
and the run ID, all passed in or read from the DigitalHub configuration. Record
a failed collection in the result with its reason. Core labels its CPU series
`seconds`; the values are CPU seconds per second, so report them as cores.

- **Where:** `impl/metrics_manager/dh_core.py`,
  `examples/tvm/benchmark_dh_tvm.py`
- **Done when:** the TVM example collects CPU and memory with no environment
  override, and a forced 401 is visible in the result file.

### M1.6 Metric window resolution (M)

Core returns a point every 15 seconds or less for a run of a few minutes. The
fixture in the repository has one point every 960 seconds only because it
covers several days. A 150-request benchmark can still end within one step, so
the window filter may keep zero or one point, and the fixed 15-second wait is a
guess.

Allow a benchmark to run for a minimum duration, not only a sample count; one
minute gives at least four points. Replace the fixed wait with polling until a
point at or after the window end arrives. Record the number of resource points
and warn below three.

- **Where:** `impl/metrics_manager/dh_core.py`, `benchmark_manager.py`
- **Done when:** the step is documented, every result states how many resource
  points its averages rest on, and a run shorter than three steps carries a
  warning.
- **Depends on:** M1.5

### M1.7 Per-sample error handling (S)

One failed request aborts the run and loses all results collected so far.

Catch failures per sample and record the sample ID and error type. Add a
`max_error_rate` threshold that stops the run early. Check it only after a
minimum number of requests, so a dead service ends the run and a few bad
samples do not. Report `error_count` and `error_rate`.

- **Where:** `benchmark_manager.py`
- **Done when:** a test with 2 failing samples out of 10 returns 8 results and
  an error rate of 0.2, and a test with a dead service stops after the minimum
  number of requests.

### M1.8 Guaranteed teardown in the TVM flow (S)

`deployTVM` starts every service before any benchmark runs. If a later one
fails, or a benchmark raises, the remaining services keep running on the edge
devices.

Stop every run that was started when any later step fails. In the example, wrap
the whole loop so all remaining services are stopped on exit. M3 replaces this
with a general mechanism.

- **Where:** `impl/deploy_manager/dh_core.py`,
  `examples/tvm/benchmark_dh_tvm.py`
- **Done when:** a test that fails on the second node shows `stop` called for
  every started run.

### M1.9 Testbed URL mismatch (S)

The code appends `ipcei-testbed.internal` to the full hostname. The docstring
and the unit test expect it to replace the domain, so the test fails at the
current commit.

The testbed resolves the hostname with the domain replaced, so the docstring
and the test are right. Fix the code to replace the domain. Move the domain out
of the library into a parameter or environment variable.

- **Where:** `impl/deploy_manager/dh_core.py` (line 182),
  `tests/test_dh_core_deploy_manager.py` (line 46)
- **Done when:** the test passes and no environment-specific hostname remains
  in library code.

### M1.10 Schema-valid result files (S)

The example adds `profile`, `target_architecture` and `run_id` at the root,
which `json/metrics_schema.json` forbids. `service_id` holds a URL, which is
`localhost` under port-forwarding.

Add a `context` object to the schema for these fields. Set `service_id` to the
run ID. Validate the document before writing it.

- **Where:** `json/metrics_schema.json`, `examples/tvm/benchmark_dh_tvm.py`,
  `tests/`
- **Done when:** a test validates a saved result against the schema.

### M1.11 Portability and readiness (S)

`DHCLI_HOME` resolves only `dhcli.exe`, so it works on Windows alone. In direct
mode the model metadata is fetched once, although a run in `RUNNING` state may
not accept requests yet.

Resolve both `dhcli` and `dhcli.exe`. Retry the metadata request until it
succeeds or a timeout expires.

- **Where:** `impl/deploy_manager/dh_core.py`
- **Done when:** tests cover a Linux-style `DHCLI_HOME` and a service that
  becomes ready after two failed probes.

## M2. Core contracts

M2 makes the task a first-class object and removes the hidden links between
loader, invoker and evaluator. It is done when both tasks run through
`BenchmarkManager` alone, locally and against the example Open Inference
servers, and each example script only declares its components.

### M2.1 Package layout (S)

The abstract bases live under `impl/`, while `abstract/` holds only
`AudioSample`.

Move the bases into `task_benchmark/core/` and keep `impl/` for
implementations. Re-export the old import paths for one release with a
deprecation warning.

- **Where:** `task_benchmark/core/` (new), `task_benchmark/impl/*/__init__.py`
- **Done when:** old and new imports both work, and the old ones warn.

### M2.2 `Sample` and a re-iterable loader (M)

A loader yields `(id, data)` and exposes ground truth through side methods such
as `labels_for`, filled only after a sample was yielded. Loaders are
single-use, and their constructors differ, so they cannot be built from
configuration.

Yield `Sample(id, input, reference, work_units, meta)`. Make `__iter__` return
a fresh iterator. Give every loader the same constructor shape: a source, then
`split`, `max_samples`, `seed` and free options. Share one image-decoding
helper across the four image loaders. Each sample carries its size as
`work_units`: 1 for an image, seconds for audio. Each loader declares the set
of tasks it serves.

- **Where:** `core/data_loader.py`, all of `impl/data_loader/`
- **Done when:** `labels_for` and `transcript_for` are gone, and one loader
  instance can be iterated twice with identical output.
- **Depends on:** M1.1

### M2.3 Accumulating evaluator contract (M)

An evaluator returns one number in the range 0 to 1 per sample. That rules out
top-5 accuracy, F1 and corpus word error rate, and forces WER to be clipped.
Per-sample numbers of any kind also cannot carry the boxes and masks that
detection and segmentation metrics need.

Make the evaluator an accumulator. `update(sample, prediction)` takes in one
prediction, and `compute()` returns the final metrics. Each metric declares its
unit and whether higher is better, and each value states how many samples it
rests on. An evaluator is created anew for every run and keeps the least state
its metric allows. Provide top-1 and top-5 for classification, and corpus WER
plus mean per-clip WER for transcription.

- **Where:** `core/evaluator.py`, `impl/evaluator/`
- **Done when:** evaluators take no loader or invoker argument, a test checks
  corpus WER against a hand-computed value, and the `top-k` evaluator holds
  only counters.
- **Depends on:** M2.2

### M2.4 Model adapter and transport (L)

Model-specific preprocessing sits in an example class named
`BatchedImageInvoker`, which does not batch. Label alignment is a
case-insensitive string comparison, worked around with placeholder labels. The
transcription invoker has its own HTTP client with fixed tensor names.

Split the invoker into two parts. A model adapter owns `preprocess` and
`postprocess`, including tensor names and the class-index mapping. A transport
owns `infer`, `ready` and `close`, and works as a context manager. Each adapter
declares its level: task level, where the service takes the task's own input,
or tensor level, where the client prepares model tensors.

A request carries tensors and a parameter map. The transport sends the map as
Open Inference request parameters, where task-level services read values such
as `top_k` or `language`. The adapter checks the model metadata once, before
the first timed call. One request carries one sample; batching is not part of
this version.

Compare class indices within a named label space, not label strings. A
classification prediction is a list of scored labels; the index of a label
stays empty when its text cannot be resolved. Add the `BYTES` datatype to the
generic Open Inference transport so transcription can use it.

- **Where:** `core/invoker.py`, `impl/invoker/`,
  `examples/tvm/benchmark_dh_tvm.py`
- **Done when:** the resize and crop code is in the library, both tasks share
  one Open Inference transport, and no placeholder labels remain.
- **Depends on:** M1.2, M1.3

### M2.5 Task definition (S)

"Task" exists today only as a folder name.

Add a `Task` object holding the task name, the sample and prediction types, the
default evaluators, the primary metric, the work unit and the accepted
parameters with their defaults. Name tasks as `task-inference` does: register
`image-classification` and `automatic-speech-recognition`, and keep
`text-transcription` as an alias.

Loaders, adapters and evaluators declare the set of tasks they serve, since
several serve more than one. Where one service is evaluated in several ways,
each variant is a task of its own, named `<task>/<variant>`.

- **Where:** `core/task.py` (new), `impl/tasks/` (new)
- **Done when:** a mismatched loader and evaluator are rejected at construction
  with a clear message, and an evaluator that lists two tasks is accepted for
  both.
- **Depends on:** M2.2, M2.3, M2.4

### M2.6 `BenchmarkManager` owns the whole run (M)

The manager takes a loader, an invoker and an evaluator. Collecting and merging
resource metrics is done by the example script.

Give the manager metrics managers and a load configuration. Run fixed phases:
ready, idle baseline, warm-up, measure, collect runtime metrics, score,
summarise. Return a typed `RunResult`.

Keep the predictions of the first pass over the dataset and score them after
measuring. Evaluator cost then stays out of the measurement window, and no
sample counts twice when the dataset is repeated.

Report two groups of timing figures. Per request: latency, end-to-end time and
time per work unit. Per device: throughput and work rate over the wall-clock
window, with the share of the window the driver spent outside requests. Keep
the latency of the first request.

- **Where:** `benchmark_manager.py`, `examples/tvm/benchmark_dh_tvm.py`
- **Done when:** `merge_dhcore_metrics` is deleted from the example, a test
  with a mock metrics manager shows runtime metrics in the result, and a test
  with a slow fake evaluator shows unchanged throughput.
- **Depends on:** M1.5, M1.7, M2.3

### M2.7 Result model, version 2 (M)

The current output is a list of series with a service identifier and a time
window. It does not say which model, dataset or hardware profile was measured.

Define `RunResult`, which the run layer returns, and `CaseResult`, which wraps
it with the context of the case. Give them one JSON schema with a version
field. It carries:

- identity: the fully resolved case, with task and parameters, model, adapter
  and its level, dataset, target, load and evaluators; the dataset revision and
  the number of scored samples;
- context: deployment identifiers, driver location, and lifecycle timings for
  preparation, time to ready and the first request;
- quality metrics, each with its sample count and an interval where one exists;
- latency statistics, time per work unit, throughput, work rate, the driver's
  share of the window, and error rate;
- runtime metrics: a list of entries, each with name, labels, unit, scope,
  source, summary, baseline and number of points;
- environment: library version and timestamps.

Raw series stay available as an optional section.

- **Where:** `core/result.py` (new), `json/result_schema.json` (new)
- **Done when:** every example writes a result that validates against the new
  schema.
- **Depends on:** M1.10

### M2.8 Load patterns (M)

Requests are sent one at a time, so throughput under load is never measured,
although `json/model_schema.json` requires it.

Add the `sequential` and `concurrent` patterns, each ending after a sample
count or a minimum duration. One request carries one sample; batching is left
out of this version. Compute throughput and work rate from completed requests
and work units over the wall-clock window, never from summed request times.

- **Where:** `benchmark_manager.py`, `core/load.py` (new)
- **Done when:** a test with a fake 10 ms invoker at concurrency 4 reports
  about 400 requests per second, and the same work rate.
- **Depends on:** M2.6

### M2.9 Port examples and component docs (S)

Rewrite the Hugging Face and Open Inference examples and the pages under
`docs/` for the new contracts.

- **Where:** `examples/`, `docs/`
- **Done when:** every example runs as documented from a clean checkout.

### M2.10 Open-ended runtime metrics (M)

The metrics manager contract covers CPU and memory only. Decisions about edge
hardware also need GPU load, power and temperature.

Let a benchmark request metrics by name. Define the request and series types,
with unit, kind (gauge or counter), scope (`service` or `node`), source and
summary. Fix the meaning of well-known names such as `cpu`, `memory`,
`gpu_utilization` and `power`; any other name is a custom metric with its own
query.

A manager is connected to what it measures when it is created. It offers
`start`, `collect(window, metrics)` and `stop`, so a source can be sampled
while the benchmark runs. The benchmark manager takes several managers and
sends each request to the one named in it, or to the first that supports it.

Report the status of each metric on its own. Store the metrics as a list of
labelled entries in the `runtime_metrics` section of the result, so one name
can give several series. Return the extra series Core offers under their Core
names.

- **Where:** `core/metrics_manager.py`, `impl/metrics_manager/`,
  `core/result.py`
- **Done when:** a test collects one well-known and one custom metric from two
  mock sources into one result, a failing metric leaves the other intact, and
  a name with two labelled series gives two entries.
- **Depends on:** M2.6, M2.7

### M2.11 Repeats, spread and intervals (M)

One measurement on a shared edge device does not show how stable it is, and an
accuracy on a few hundred samples is quoted without its uncertainty.

Add `repeats` and `cooldown_s` to the load configuration. Each repeat is a
round: one measure and collect pass on the same running service. Report the
figures of each round, latency statistics pooled over all rounds, and the
spread between rounds for mean latency, throughput and each runtime metric.
Report a Wilson 95% interval for every quality metric that is a share of
samples.

- **Where:** `core/load.py`, `benchmark_manager.py`, `core/evaluator.py`,
  `core/result.py`
- **Done when:** a three-round run lists three rounds and their spread, and a
  top-1 accuracy of 0.81 on 500 samples is reported with the interval 0.77 to
  0.84.
- **Depends on:** M2.3, M2.6, M2.7

## M3. Provisioning and lifecycle

M3 turns preparation, deployment and teardown into an interface, with
DigitalHub as one implementation. It is done when the TVM example is a
provisioner plus one case-runner call, and a failure in any phase leaves no
service running.

### M3.1 `Deployment` object (S)

`deployTVM` returns `(profile, architecture, url)` tuples. The example then
recovers the run ID from the URL with a regular expression, although the run
object was available when the service started.

Return a `Deployment` with endpoint, protocol, served model name, profile,
architecture, and a provider handle holding project and run ID. For a model
loaded in process it also carries the loaded object, which is never written to
a result. Deprecate `extract_run_id`.

- **Where:** `core/deployment.py` (new), `impl/deploy_manager/dh_core.py`
- **Done when:** no caller parses a service URL to find a run.

### M3.2 `Provisioner` interface (M)

The deploy manager has no base class and mixes generic run cloning with a TVM
pipeline.

Define four operations. `prepare(model, target)` builds what a target needs,
or finds what an earlier call built, so it is safe to call again.
`deploy(prepared, target, labels)` is a context manager that yields a
`Deployment` and always tears it down on exit. `metrics_manager(deployment)`
returns the matching runtime-metrics source, already connected.
`sweep(campaign)` stops services that interrupted cases left behind (M3.11).

- **Where:** `core/provisioner.py` (new)
- **Done when:** the interface is documented and M3.3 to M3.5 implement it.
- **Depends on:** M3.1

### M3.3 Static and local provisioners (S)

The same runner must work without a platform.

Add a static-endpoint provisioner, which takes a URL and tears nothing down,
and a local one, which runs a Hugging Face model in process. Add the
`local-process` metrics manager, which samples CPU and memory of the driver
process with `psutil` while the benchmark runs.

- **Where:** `impl/provisioner/static.py`, `impl/provisioner/local.py`,
  `impl/metrics_manager/local_process.py` (new)
- **Done when:** the Hugging Face and docker-compose examples run through the
  case runner of M3.7, and the local run reports `cpu` and `memory`.
- **Depends on:** M2.10, M3.2

### M3.4 DigitalHub provisioner for existing serve runs (M)

The design document's input is an existing serve run plus a list of profiles.
`deploy()` already clones a run per profile, but it returns bare URLs and has
no teardown.

Refactor it into a provisioner. Use the SDK's `run.wait(timeout=...)`, which in
version 0.16.1 waits for the service of a serve run. Probe readiness before
yielding. Stop the run on exit. Make the access path pluggable: direct,
`dhcli port-forward`, or a rewritten hostname.

- **Where:** `impl/provisioner/digitalhub.py` (new),
  `impl/deploy_manager/dh_core.py`
- **Done when:** one existing serve run is benchmarked on two profiles and both
  clones are stopped afterwards.
- **Depends on:** M1.9, M1.11, M3.2

### M3.5 TVM preparation step (M)

Build and compile run on every invocation of `deployTVM`, even when the
compiled model already exists.

Move build and compile into `prepare`. Name the output from the model
reference, the target architecture and a hash of the build settings, and look
it up in the platform before building. A cache in memory would not survive
across processes or platform jobs. Keep `deployTVM` as a deprecated wrapper and
drop the misspelled `complile-resources` key.

- **Where:** `impl/provisioner/digitalhub_tvm.py` (new), `examples/tvm/*.yml`
- **Done when:** a second run of the same plan, in a new process, performs no
  build or compile.
- **Depends on:** M3.4

### M3.6 Metrics manager bound to a deployment (S)

The metrics manager reads the token by parsing `~/.dhcore.ini` itself, while
the deploy manager authenticates through the SDK. An expired token fails the
collection at the end of a long run.

Create the metrics manager from a `Deployment`. Take endpoint and credentials
from the SDK configuration. Refresh the token once on a 401 response. The
driver's clock may differ from the cluster's: read the server's time once and
shift the measurement window by the difference.

- **Where:** `impl/metrics_manager/dh_core.py`
- **Done when:** one credential source serves deployment and metrics, a test
  covers the refresh, and a test with a skewed clock still selects the right
  points.
- **Depends on:** M1.5, M3.1

### M3.7 Case runner (M)

A benchmark case is one model on one target. Today its lifecycle is spread over
two functions in the TVM example.

Add `run_case(case, provisioner)`. It prepares the dataset and the model
before anything is deployed. It then deploys, builds the invoker and the
metrics managers from the case and the `Deployment`, runs the
`BenchmarkManager` and tears down. It records the lifecycle timings:
preparation, time to ready and first-request latency. It returns a
`CaseResult` with status `ok`, `failed` or `skipped`, and the reason.

- **Where:** `core/runner.py` (new)
- **Done when:** the TVM example calls `run_case` in a loop and holds no
  lifecycle code, and a missing dataset fails the case before any deployment.
- **Depends on:** M2.6, M3.2

### M3.8 Lifecycle tests (S)

Add a fake provisioner that can fail in any phase. Test each failure point and
assert that teardown ran.

- **Where:** `tests/test_runner.py` (new)
- **Done when:** failures in dataset preparation, model preparation, deploy,
  readiness, measurement and collection are each covered.
- **Depends on:** M3.7

### M3.9 Prometheus metrics manager (M)

Core's endpoint returns a fixed set of series. Prometheus can supply almost any
metric an exporter publishes.

Add a metrics manager that runs range queries over the measurement window.
Take URL, credentials and step from the spec.

Queries are PromQL templates with `$name` placeholders, since PromQL uses
braces itself. Run and project come from the deployment. Namespace, pod and
node come from a discovery query on the deployment's series. Ship built-in
queries for `cpu` and `memory` on DigitalHub, based on the `dhcore_run` label.

Read counters raw and differentiate them over the exact window. A server-side
`rate()` over a fixed range would mix time before the run into a short window.
Correct the window for the offset between the driver's clock and the server's.

- **Where:** `impl/metrics_manager/prometheus.py` (new)
- **Done when:** a test parses `examples/json/prometheus_metrics.json` into a
  series and derives a CPU rate from its counter, and a run against the
  platform returns `cpu`, `memory` and one custom metric.
- **Depends on:** M2.10, M3.6

### M3.10 Power and energy per inference (S)

`json/model_schema.json` asks for consumption, and nothing measures it.

Power comes from an external meter on each device, such as a metered plug.
Export the meter readings to Prometheus, and let the spec say which meter
belongs to which profile. Collect `power` at node scope through the Prometheus
manager. Derive `energy` over the measurement windows of all rounds, and
`energy_per_request`.

A meter measures the whole device, including its power supply. Measure an idle
window before warm-up and report it as the baseline of each metric, so the idle
draw of the device can be subtracted.

- **Where:** `core/metrics_manager.py`, `benchmark_manager.py`
- **Done when:** a result on one edge device holds `power` with its baseline,
  `energy` and `energy_per_request`.
- **Depends on:** M3.9, and a meter on the device whose readings reach
  Prometheus.

### M3.11 Orphan sweep and cleanup (S)

A context manager does not run when the driver is killed or loses its
connection. A service can then outlive its case on an edge device.

Label every serve run the provisioner starts with the tool name, the campaign
and the case identifier. Implement `sweep(campaign)`, which lists the labelled
runs that are still active and stops them. Call it when a campaign starts and
when it ends, and expose it as a cleanup command (M4.7).

- **Where:** `core/provisioner.py`, `impl/provisioner/digitalhub.py`
- **Done when:** a test kills a case in mid-run, and the next sweep stops its
  service.
- **Depends on:** M3.4

## M4. Declarative spec and matrix runner

M4 lets one file describe a campaign of many models on many profiles, and one
command run it. It is done when a spec with at least two models and two
profiles completes despite one failing case, resumes without repeating finished
cases, and emits `model.json`.

### M4.1 Component registries (M)

Every example imports concrete classes and wires them by hand. The README
describes an `implementation_registry` that does not exist.

Add a registry: one table per component kind, from a name to the import path
of a class. A class is imported only when it is created. Accept an import path
wherever a name is expected, so code outside the package needs no
registration. Registration through entry points is left until an external
package needs short names.

- **Where:** `core/registry.py` (new)
- **Done when:** every built-in component can be created from a name and a
  dictionary of options, and so can a class named by its import path.
- **Depends on:** M2.5, M3.2

### M4.2 Benchmark spec (M)

Configuration is split between YAML plans, environment variables and constants
in example scripts.

Define one validated spec. It covers the campaign name, the task and its
parameters, the dataset, the models with adapter and transport, the serving
runtimes, the targets, load, evaluators, metrics, the orchestrator and the
output. A serving runtime is a named provisioner with its settings; a spec may
hold several, and a model may narrow the list. `load` is one setting or a list
of settings. Document which constructor argument each field
becomes. Report validation errors with the path of the offending field.
Migrate the files under `examples/tvm/`.

```yaml
name: edge-classification
task: image-classification
parameters: {top_k: 5}
dataset: {loader: imagenette160, split: val, max_samples: 500, seed: 0}
models:
  - {name: yolo26n-cls, source: store://<project>/model/onnx/yolo26n-cls:<id>, format: onnx, adapter: imagenet-224}
targets:
  - {profile: raspberrypi5, arch: arm64_pi5}
  - {profile: jetson-orin, arch: arm64}
load: {warmup: 20, min_duration_s: 120, repeats: 3}
runtimes:
  tvm: {provisioner: digitalhub-tvm, project: <project>}
```

- **Where:** `core/spec.py` (new), `json/spec_schema.json` (new),
  `examples/tvm/*.yml`
- **Done when:** the TVM example runs from a spec file alone, with no
  environment variables.
- **Depends on:** M4.1

### M4.3 Matrix expansion (S)

Expand four dimensions into cases: models, serving runtimes, targets and load
settings, with include and exclude rules and per-case overrides. A resource
configuration is a target, so one profile may appear several times. Comparing
ways to serve a model, and finding its capacity under a latency budget, need
cases that differ only in runtime or in load.

Resolve each case fully: fill in defaults, and replace names by components and
their options. Give it a stable identifier, a hash of the resolved case. The
hash covers task parameters, model, adapter, transport, serving runtime,
target, dataset, load, evaluators and metrics. Store the resolved case in the
result.

- **Where:** `core/matrix.py` (new)
- **Done when:** a test shows the same spec always yields the same case
  identifiers; changing one task parameter or adapter option changes the
  identifier; and two models on two runtimes, three targets and two load
  settings give 24 cases.
- **Depends on:** M4.2

### M4.4 Plan, orchestrator interface and local scheduler (M)

Running two cases on one device at the same time distorts both measurements.
Running devices one after another wastes time. Teams also schedule work in
different ways, so the mechanism must be replaceable.

Add `CampaignPlan`: the resolved cases still to run, their preparations, a
device key per case and a parallel limit. Add the `Orchestrator` interface with
`check`, `submit`, `wait`, `collect` and `cancel`. State its contract: each
case runs once, cases of one device never overlap, each preparation runs once
and first, at most the limit runs at once, and a failed case stops nothing.
Write the contract as a test suite that any orchestrator can be run against.

Add the built-in scheduler with the `subprocess` executor as the `local`
orchestrator. It runs each case in a fresh local process, so cases do not share
state. The parallel limit defaults to 1.

- **Where:** `core/plan.py`, `core/orchestrator.py`, `core/scheduler.py`,
  `core/executor.py` (new), `tests/orchestrator_contract.py` (new)
- **Done when:** the `local` orchestrator passes the contract tests with a fake
  provisioner: no overlap within a device, and a single prepare call per
  model, serving runtime and architecture.
- **Depends on:** M3.7, M4.3

### M4.5 Result store and resume (S)

A campaign on edge hardware can take hours, and a late failure should not
repeat earlier cases.

Write one result file per case under a campaign directory, plus an index. A
resume option skips cases that completed. Failed cases are retried on request.
The directory is named after the `name` of the spec, so a spec that gains a
model runs only the new cases. The store is also the file sink. Results that a
platform orchestrator leaves in the platform are collected into it.

- **Where:** `core/store.py` (new)
- **Done when:** a campaign interrupted after two of four cases finishes the
  other two on resume.
- **Depends on:** M2.7, M4.3

### M4.6 Reducers and `model.json` (M)

`json/model_schema.json` describes the input of the deployment indicator, but
no code produces it.

Reduce a campaign into one `model.json` per model, with one testbed entry per
successful case. Map every required field, including `type` and `params`, and
write values with their units where the schema expects strings, such as
`21ms`. Translate profile and target names to those of `cluster.json` (M4.8).
Also produce a comparison document in Markdown from the results table of
M4.9.

Change the schema as decided. Make `avgConsumption` and `avgAccuracy`
optional: power is filled only when a power
metric is collected (M3.10), and not every task has an accuracy. Add a
`quality` object for tasks whose primary metric is not an accuracy, such as
word error rate.

- **Where:** `core/report.py` (new), `json/model_schema.json`
- **Done when:** the output of a two-profile campaign validates against the
  schema.
- **Depends on:** M2.7, M4.5

### M4.7 Command-line interface (S)

Add `task-benchmark run <spec>` with resume and case-filter options. It builds
the plan, sweeps orphans, submits the plan to the orchestrator, waits, collects
the results and writes the reports. For an orchestrator that runs detached,
`--no-wait` returns after submission, and `task-benchmark collect <campaign>`
finishes later. Add `task-benchmark report <campaign>`, and
`task-benchmark cleanup <campaign>`, which runs the sweep of M3.11.

- **Where:** `task_benchmark/cli.py` (new), `pyproject.toml`
- **Done when:** the README quick start is two commands.
- **Depends on:** M3.11, M4.4, M4.5, M4.6

### M4.8 Cluster descriptor check (S)

`json/cluster_schema.json` describes the nodes, but nothing reads it.

Load `cluster.json` when given. It names profiles and targets differently from
the platform: `JetsonOrin` and `arm` there, `jetson-orin` and `arm64` in a
spec. Let the spec carry a map between the two. Check that every target
profile maps to a node, and its architecture to one of the node's targets.

Add an optional `count` to a node entry of `json/cluster_schema.json`: the
number of devices that share the profile, one when absent. The deployment
indicator needs it to check that replicas fit.

- **Where:** `core/cluster.py` (new), `json/cluster_schema.json`,
  `json/cluster.json`
- **Done when:** a spec naming an unknown profile fails before any deployment
  starts, the example spec passes against `json/cluster.json`, and the schema
  accepts a node with a count.
- **Depends on:** M4.2

### M4.9 Results table (S)

A campaign leaves one document per case. Filtering and comparing cases, by
hand or in the deployment indicator, means opening each one.

Add a reducer that writes one row per case: the identity of the case, its
dimensions (task, model and version, serving runtime, profile, architecture,
resources, load, dataset, task parameters) and its figures (quality metrics
with intervals, latency statistics, throughput, work rate, error rate, runtime
metrics with baselines, lifecycle timings). Values are numbers in base units.
Failed cases are rows with their status. Write the table as `results.csv` in
the campaign directory.

- **Where:** `core/report.py`
- **Done when:** a two-model, two-profile campaign gives a table with one row
  per case, and the comparison document of M4.6 is built from it.
- **Depends on:** M2.7, M4.5

## M5. Benchmark inside DigitalHub

M5 runs one case as a platform job, next to the service it measures. It is done
when a case submitted as a `python+job` run reports its result as run metrics
and an artifact, with no local machine involved after submission.

### M5.1 Slim packaging (L)

`torch`, `transformers` and `tritonclient` are hard dependencies, even for a
client that only calls a remote service. `task-inference` is required but never
imported, and `pyyaml` is imported but not declared.

Keep the core install small. Move heavy packages into extras for Hugging Face,
gRPC, audio and DigitalHub. Use NumPy arrays at the transport boundary so the
core no longer needs `torch`. Move `task-inference` into an extra as well,
since the task-level adapters of M7.1 use it, and declare `pyyaml`.

- **Where:** `pyproject.toml`, `abstract/audio_sample.py`,
  `impl/data_loader/`, `impl/invoker/open_inference/`
- **Done when:** a base install imports `task_benchmark` and runs an Open
  Inference HTTP benchmark without `torch`.
- **Depends on:** M2.4

### M5.2 Datasets as platform entities (M)

Loaders download public archives to a local cache. Inside the platform, the
dataset should be a versioned entity.

Let a loader take a `store://` reference to an artifact or dataitem and fetch
it through the SDK. Add a script that uploads the ImageNette160 validation
split. Record the entity version in the result.

- **Where:** `impl/data_loader/`, `examples/digitalhub/` (new)
- **Done when:** a benchmark run reads its dataset from a `store://` input and
  the result names the version.
- **Depends on:** M2.2

### M5.3 Benchmark job function (M)

Package the case runner as a `python+job` function. Its handler receives the
project, the run and one resolved case, and calls `run_case`. Add a second
handler, `benchmark_prepare`, which prepares one model for one target, so an
orchestrator can run preparation as a step of its own. Bake the
dependencies with `python+build`. Add an access path that uses the in-cluster
service address, so no port-forward or hostname rewrite is needed.

- **Where:** `examples/digitalhub/benchmark_function.py`, `function.yaml`
  (new), `impl/provisioner/digitalhub.py`
- **Done when:** `dhcli run python+job` on the function benchmarks one existing
  serve run and completes.
- **Depends on:** M3.7, M5.1

### M5.4 Result logging to the platform (S)

Log scalar metrics with `run.log_metric`. Log the full result with
`project.log_artifact`. Attach the summary to the Model entity with
`model.log_metrics`, keyed by profile.

- **Where:** `impl/sink/digitalhub.py` (new)
- **Done when:** the result is visible on the run, as an artifact, and on the
  model.
- **Depends on:** M2.7, M5.3

### M5.5 Driver placement (S)

A benchmark job on the same device as the service competes with it for CPU and
memory.

Add a `driver_profile` setting to the spec. Record the node the driver ran on.
Reject a spec whose driver profile equals a target profile, unless it
explicitly allows a co-located driver.

- **Where:** `core/spec.py`, `examples/digitalhub/`
- **Done when:** the result states the driver node, and the documentation gives
  the placement rule.
- **Depends on:** M4.2, M5.3

### M5.6 Credentials inside a run (S)

The job must clone and stop serve runs and read resource metrics with the
credentials the platform injects into it.

The injected token allows these operations in its own project, so no extra
secret is needed. Verify it with one run and document it.

- **Where:** `impl/provisioner/digitalhub.py`,
  `impl/metrics_manager/dh_core.py`
- **Done when:** the job starts, measures and stops a serve run with no user
  token supplied.
- **Depends on:** M3.6, M5.3

### M5.7 Local versus in-platform comparison (S)

Run the same case from a laptop and as a platform job, and compare the request
latency. The difference is the network overhead that external runs add.

- **Where:** `docs/`
- **Done when:** the two figures are published for both testbed profiles.
- **Depends on:** M5.3

## M6. Platform orchestration and handoff

M6 runs the whole matrix inside the platform, through the orchestrator a team
chooses, and delivers its output to the deployment indicator. It is done when a
spec submitted to the platform produces `model.json` for every model without
further manual steps, and every platform orchestrator that is implemented
passes the contract tests of M4.4.

M6.2, M6.7 and M6.8 are three implementations of one interface. M6.2 is built
first and closes the milestone. M6.7 and M6.8 follow when a team needs them.

### M6.1 Platform orchestration spike (M)

Three orchestrators are planned for the platform. Each rests on platform
behaviour that is not yet verified.

Run a two-case plan on each mechanism and record the answers:

| Mechanism | Questions |
| --- | --- |
| Platform jobs | The injected token has the project's run permissions. Can a `python+job` run also start other job runs, wait for them and read their artifacts? |
| Hydra | Subtasks are separate runs with their own profile. What happens to a sweep when one subtask fails? |
| Hera | Can the cases of one device be chained while other chains run in parallel? Does a failed step stop its chain? |

The platform-jobs part comes first. The Hydra and Hera parts can wait until
M6.7 and M6.8 are scheduled.

- **Where:** a decision note under `docs/`
- **Done when:** each answer is recorded, and the mappings in section 10.6 of
  the design document are confirmed or corrected.
- **Depends on:** M5.3

### M6.2 `digitalhub-jobs` orchestrator (M)

Add the `digitalhub-job` executor to the built-in scheduler. For each case it
submits one run of the benchmark function with the resolved case, waits for it
and reads the result artifact back. Package the scheduler as a campaign
function, so a whole campaign is one platform run. Order, locking and
preparation stay those of the scheduler.

- **Where:** `impl/orchestrator/digitalhub_jobs.py`,
  `examples/digitalhub/campaign_function.py` (new)
- **Done when:** the orchestrator passes the contract tests, and a two-model,
  two-profile spec runs as one campaign run with one job run per case.
- **Depends on:** M4.4, M5.3, M6.1

### M6.3 Device exclusivity on every orchestrator (S)

Each orchestrator keeps cases off a shared device in its own way, and a plan
can be submitted twice by mistake. One profile is one device today, but a
profile may cover several nodes later.

Use the profile as the device key of the plan. Record the node of each serve
run in the result, so the key can become the node later without a new result
format. In the case runner,
look for another labelled benchmark service on the same device while the case
runs, and mark the result `device_shared`. Reports leave such results out
unless asked.

- **Where:** `core/runner.py`, `core/plan.py`, `core/report.py`
- **Done when:** two cases forced onto one device at the same time are both
  marked, whichever orchestrator ran them.
- **Depends on:** M3.11, M4.4

### M6.4 Report function (S)

Package the reducers of M4.6 and M4.9 as a platform function,
`benchmark_report`. It collects the case results of a campaign, logs the
results table as a dataitem of kind `table` and `model.json` as an artifact,
and attaches the summary to each Model entity. Any orchestrator can run it as its
last step.

- **Where:** `examples/digitalhub/report_function.py` (new)
- **Done when:** a platform campaign ends with the results table as a dataitem
  and one `model.json` artifact per model.
- **Depends on:** M4.6, M4.9, M5.4

### M6.5 Handoff to the deployment indicator (S)

The indicator needs benchmark results, the cluster description and user
constraints.

Fix where `model.json` and `cluster.json` are stored and how they are named and
versioned. Add a schema version to both.

- **Where:** `json/`, `docs/`
- **Done when:** the indicator component can find both files for a given model
  from documented locations.
- **Depends on:** M6.4

### M6.6 Re-benchmark on a new model version (S, optional)

Attach a trigger that starts the campaign when a new version of a benchmarked
model is registered. The trigger starts whatever the orchestrator submits: the
campaign function, the sweeps or the workflow.

- **Where:** `examples/digitalhub/`
- **Done when:** registering a new model version starts a campaign.
- **Depends on:** one of M6.2, M6.7 and M6.8

### M6.7 `digitalhub-hydra` orchestrator (M)

Some teams already sweep configurations with the DigitalHub Hydra runtime and
want campaigns to run the same way.

Register the benchmark function as a `hydra` function as well. Write the
resolved cases of the plan into a Hydra configuration and sweep over the case
identifier, so Hydra launches the cases and the identifiers stay those of M4.3.
Submit one `hydra+job` run per device key with one worker: the cases of a
device run in sequence, and devices run side by side. Each subtask is a
separate platform run, so set the driver profile on the launcher. Run the
preparations before the sweeps. Collect the results from the subtask runs.

- **Where:** `impl/orchestrator/digitalhub_hydra.py`,
  `examples/digitalhub/hydra_function.py` (new), `pyproject.toml`
- **Done when:** the orchestrator passes the contract tests, and a two-model,
  two-profile spec gives the same case identifiers as the other orchestrators.
- **Depends on:** M4.4, M5.3, M6.1

### M6.8 `digitalhub-hera` orchestrator (M)

Other teams want the campaign as a workflow graph in the platform console.

Generate a Hera pipeline from the plan: a step per preparation, a step per case
that depends on its preparation, the cases of one device key chained, and a
last step for the report. Register it as a `hera` workflow and run it. A case
step succeeds even when the case failed, so the chain continues; the failure is
in the result. For resume, generate the workflow from the cases that remain.

- **Where:** `impl/orchestrator/digitalhub_hera.py`, `examples/digitalhub/`
  (new), `pyproject.toml`
- **Done when:** the orchestrator passes the contract tests, and a two-model,
  two-profile spec runs as one workflow run whose timestamps show no overlap
  on a device.
- **Depends on:** M4.4, M5.3, M6.1, M6.4

## M7. Task catalogue

M7 widens the framework from two tasks to the eleven defined in section 15 of
the design document. It depends only on M2 and can run alongside M3 to M6. It
is done when every task runs against a reference server with its evaluators.

The video tasks are deferred. Their subtasks, M7.11 and M7.12, were removed on
2026-12-08, and the two identifiers are kept free for their return.

M7.1 to M7.3 come first, because the tasks build on them. The tasks then follow
the order the team set:

1. object detection (M7.5);
2. image anonymization (M7.9);
3. image segmentation and mask generation (M7.6);
4. the remaining tasks (M7.4, M7.7, M7.8, M7.10).

### M7.1 Task-level adapters (M)

A service built on `task-inference` accepts the task's own input, such as
encoded image bytes, and does its own preprocessing. Today every model needs
client-side tensor code.

Add one generic adapter per task. It builds requests and parses responses with
the input and output schemas of `task-inference`. Task parameters travel as
request parameters; the adapter checks them against the parameters the server
lists in its metadata. Record the adapter level in the result.

- **Where:** `impl/invoker/task_level.py` (new), `pyproject.toml`
- **Done when:** image classification runs against a `task-inference` server
  with no model-specific client code.
- **Depends on:** M2.4

### M7.2 Reference servers for integration tests (S)

Each new task needs a service to test against.

Build test servers from the example servers that `task-inference` ships, with
one small model per task. Start them in the integration job of X3.

- **Where:** `tests/integration/` (new), the CI workflow
- **Done when:** the integration job starts a server for every image and audio
  task.
- **Depends on:** M7.1, X3

### M7.3 Label spaces and classification metrics (M)

A task-level service returns label text, and the same class is spelled
differently by datasets and models.

Add a registry of label spaces, each with the canonical name and aliases of its
classes. Resolve returned labels to indices through it. A label that cannot be
resolved keeps an empty index, which the `top-k` evaluator counts and reports
as `unmapped_label_rate`. Add the `classification-f1` and `multilabel-map`
evaluators.

- **Where:** `core/labels.py` (new), `impl/evaluator/`
- **Done when:** label text from a service resolves to indices, and an unknown
  label shows up in `unmapped_label_rate` and not as a silent miss.
- **Depends on:** M2.3, M2.4

### M7.4 Zero-shot image classification and audio classification (M)

Add both tasks. For zero-shot, build the candidate labels from the dataset's
class names and a prompt template, and record both in the result. For audio,
add a Speech Commands loader, and register the `audio-classification/multilabel`
variant, which reports `map`.

- **Where:** `impl/tasks/`, `impl/data_loader/`
- **Done when:** each task reports its metrics on one dataset.
- **Depends on:** M7.1, M7.3

### M7.5 Object detection, standard and zero-shot (M)

Add both detection tasks, a COCO val2017 loader with box annotations, and the
`coco-detection` evaluator on top of `pycocotools`. Between updates the
evaluator keeps boxes, not images. Enforce a low score threshold for quality
cases, because average precision integrates over scores.

- **Where:** `impl/tasks/`, `impl/data_loader/`, `impl/evaluator/`
- **Done when:** `map` for a published model is within one point of its
  published value.
- **Depends on:** M7.1, M7.3

### M7.6 Image segmentation and mask generation (L)

Segmentation has three variants with different references and metrics, and
mask generation has no classes at all.

Register the three variants as tasks: `image-segmentation/semantic`,
`/instance` and `/panoptic`. Add loaders for the three kinds of annotation. Add
the `semantic-segmentation`, `coco-instance-segmentation`, `panoptic-quality`
and `mask-recall` evaluators. Pass masks run-length encoded, so the predictions
of one pass fit in memory. Record the response size, because masks are large.

- **Where:** `impl/tasks/`, `impl/data_loader/`, `impl/evaluator/`
- **Done when:** each variant and mask generation report their primary metric
  on one dataset.
- **Depends on:** M7.5

### M7.7 Depth estimation (M)

Add the task, a loader for a dataset with metric depth maps, and the `depth`
evaluator. Support both alignment modes: `metric` and `scale-shift`.

- **Where:** `impl/tasks/`, `impl/data_loader/`, `impl/evaluator/`
- **Done when:** a test checks `abs_rel` and `delta_1` against hand-computed
  values, with and without alignment.
- **Depends on:** M7.1

### M7.8 Visual question answering (M)

Add the task, a VQAv2 loader that carries all accepted answers, and the `vqa`
evaluator with answer normalisation.

- **Where:** `impl/tasks/`, `impl/data_loader/`, `impl/evaluator/`
- **Done when:** a test checks `vqa_accuracy` for answers given by zero, one
  and three annotators.
- **Depends on:** M7.1

### M7.9 Image anonymization (M)

The task returns an image and a region count, not boxes, so standard detection
metrics do not apply.

Add the task and a loader with sensitive regions. Add the `anonymization`
evaluator, which compares output and input pixels, and the optional
`residual-detection` evaluator, which runs a reference detector on the output.
The task will not be extended to return the regions it hid, so pixel
comparison is the method. It misses a blurred region of uniform colour: use the
`black_box` strategy for quality cases, and document the limitation.

- **Where:** `impl/tasks/`, `impl/data_loader/`, `impl/evaluator/`
- **Done when:** a test with a synthetic image, where one of two regions is
  blurred, gives a region recall of 0.5.
- **Depends on:** M7.1

### M7.10 Speech recognition alignment (S)

Bring the existing transcription task in line with the catalogue. Add the
`language` parameter and the `cer` metric. Report the real-time factor: request
time per second of audio.

- **Where:** `impl/tasks/`, `impl/evaluator/`,
  `impl/data_loader/text_transcription/`
- **Done when:** a result holds `wer`, `cer` and `rtf`.
- **Depends on:** M2.3, M2.5, M2.6

### M7.13 Dataset licences and storage (S)

The catalogue names candidate datasets, and several restrict use or
redistribution. The policy is decided: use only datasets whose licence allows
use and redistribution. Those may also be stored in the platform (M5.2).

Check the licence of each candidate before writing its loader, and replace the
ones that fail. Start with the datasets of the tasks that come first. Some
candidates probably fail, for example ImageNet-1k, Cityscapes and KITTI, whose
terms are believed to limit use to non-commercial research; this must be
verified.

- **Where:** `docs/`, section 15 of the design document
- **Done when:** the documentation of every loader names the licence, and no
  loader uses a dataset that fails the policy.

## Cross-cutting work

These tasks run alongside the milestones and gate none of them, except X2,
which should land with M1.

### X1 README rewrite (S)

The README documents `evaluate()`, `task_benchmark.tasks` and
`implementation_registry`, none of which exist. It also links to a missing
`examples/README.md` and a missing ImageNet-1000 example.

Rewrite it for the real interface now, and again after M4 for the spec and
command line. Fix the package description in `pyproject.toml`.

- **Done when:** every snippet in the README runs.

### X2 Continuous integration (S)

The test suite is not run automatically, and one test fails at the current
commit.

Add `pytest` to the test extra and a workflow that runs unit tests without
network access on each push.

- **Done when:** the default branch shows a passing test run.

### X3 Tests against real servers (M)

The gRPC defect went unnoticed because the fake did not behave like the real
client.

Add an integration job that starts the example Open Inference servers with
docker-compose and runs one short benchmark per task over HTTP and gRPC.

- **Done when:** the integration job runs on demand and before each release.
- **Depends on:** M1.4

### X4 Repository hygiene (S)

Remove the personal Windows path from `.vscode/launch.json`. Replace
PowerShell-only commands in the docs with portable ones. Add the missing
licence headers. Translate the one Italian heading in `docs/data-loaders.md`.

- **Done when:** a new contributor on Linux or macOS can follow the docs
  unchanged.

### X5 Versioning and deprecations (S)

M2 changes import paths and contracts.

Keep a changelog. Keep deprecated paths for one minor release. Bump the version
at each milestone.

- **Done when:** each milestone has a tagged release with notes.

## Open questions and risks

Two questions still need an answer from the platform or the team; each names
the subtasks it holds up.

- [ ] Does the TVM serve runtime support the Open Inference binary data
  extension, and does it expose gRPC?
  Holds up M1.3 and M1.4.

Five risks apply across milestones:

- **Shared devices add noise.** Other workloads on an edge node distort latency
  and resource figures. Repeating each case and reporting the spread is the
  mitigation (M2.11).
- **Short runs give thin resource data.** Core samples every 15 seconds or
  less, so a one-minute benchmark rests on at least four points. M1.6 sets a
  minimum duration and warns below three points.
- **The dataset policy may rule out standard benchmarks.** Published reference
  values, such as the one M7.5 checks against, exist mostly for datasets with
  restricted licences. Where a standard dataset fails the policy, quality
  figures cannot be compared with published ones.
- **M2 breaks existing callers.** The example scripts and any external users
  depend on the current import paths. X5 keeps them for one release.
- **Three platform orchestrators are three things to maintain.** The contract
  tests of M4.4 keep them equivalent, and M6 closes with one of them, so the
  others are built only when a team needs them.
