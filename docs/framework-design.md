# Benchmark framework design

Status as of 2026-12-08. This is the **target design**. The code on the `edge`
branch implements part of the run layer only; [roadmap.md](roadmap.md) lists the
work that closes the gap, and section 13 maps today's code to this design.
Subtask identifiers such as M2.3 refer to the roadmap.

Two proposed extensions build on this design and have their own documents: the
[deployment indicator](deployment-indicator-design.md), which chooses targets
and options from benchmark results, and the
[DigitalHub extension](platform-extension-design.md) for task-based model
management and deployment.

## 1. Purpose

`task-benchmark` evaluates machine-learning models on different hardware
profiles. A benchmark is defined by a **task**, such as image classification, so
that different models doing the same task are measured the same way and their
results can be compared.

The framework answers one question per model and profile: how good are the
answers, how fast are they, and what does the service consume. The results feed
the component that recommends where to deploy a model.

## 2. Goals and non-goals

Goals:

- Compare models on the same task, and the same model on different hardware.
- Keep task logic, model specifics, transport and platform apart, so each can
  be replaced alone.
- Describe a whole campaign (many models, many profiles) in one file.
- Run the same benchmark from a laptop, as a DigitalHub job, or as a campaign
  in DigitalHub.
- Let each team choose how a campaign is scheduled: the built-in scheduler, the
  DigitalHub Hydra runtime, or a Hera workflow. The choice changes no result.
- Produce results that say what was measured, on what, and how reliably. Every
  figure carries the number of samples it rests on, and repeated rounds show
  the spread.
- Leave no deployed service behind. Teardown runs on every exit the process can
  handle. A service left by a killed process carries labels, so it can be found
  and removed.

Non-goals:

- Training or optimising models. Compilation for a target is delegated to the
  platform (the TVM runtime).
- Load testing at production scale. Load patterns exist to measure throughput
  on one device, not to stress a cluster.
- Choosing the deployment node. The framework produces the input for that
  decision.
- Request batching, in the first version. A case sends one sample per request
  (section 14).

## 3. Concepts

| Concept | Meaning |
| --- | --- |
| Task | A kind of problem with fixed input, prediction and reference types, for example `image-classification`. |
| Task parameters | Values that change what the service is asked to do, such as `top_k`, `threshold` or `language`. Part of the case. |
| Sample | One dataset item: identifier, input, reference (ground truth), work units, metadata. |
| DataLoader | Prepares a dataset and yields samples. |
| Model adapter | Model-specific conversion between a sample input and a request, and between output tensors and a prediction. |
| Transport | Sends a request to a model and returns tensors: Open Inference over HTTP or gRPC, or an in-process model. |
| Invoker | What the benchmark calls for one execution. Normally a model adapter plus a transport. |
| Evaluator | Takes in predictions and references during a run and computes quality metrics at the end. |
| MetricsManager | Collects runtime metrics of the measured service and its device: CPU and memory, and any other metric its source offers, such as GPU load or power. Local or external. |
| BenchmarkManager | Orchestrates one benchmark: one loader, one invoker, evaluators, metrics managers. |
| Round | One measurement window on a running service. A benchmark has one or more rounds. |
| Profile | A hardware profile defined by the platform, for example `jetson-orin`. |
| Target | Where a model runs: a profile, a compile architecture and resource requests. |
| Deployment | A running model service on a target, with its endpoint and platform identifiers. |
| Provisioner | Prepares models, deploys them on targets and tears them down. |
| Serving runtime | A named way to serve a model: a provisioner with its settings, such as TVM with given build options. |
| Benchmark case | One model, served by one runtime, on one target, with one dataset and one load setting. The unit of execution; "case" for short. |
| Plan | The cases of a campaign that still have to run, with what they depend on and which of them must not overlap. |
| Orchestrator | Runs a plan: decides the order of the cases, how many run at once, and where each runs. Replaceable. |
| Executor | Part of the built-in scheduler: runs one case in a local subprocess, or as a platform job. |
| Campaign | All cases generated from one spec. |
| Spec | The declarative description of a campaign. |
| Result | The outcome of one case. |

## 4. Architecture overview

The framework has four layers. Each layer only calls the one below it.

```mermaid
flowchart TB
    subgraph CAMPAIGN["Campaign layer: what to run and what to report"]
        Spec["BenchmarkSpec"] --> Matrix["Matrix expansion"]
        Matrix --> Plan["CampaignPlan"]
        Store["Result store"] --> Report["Reducers: model.json, comparison"]
    end
    subgraph ORCH["Orchestration layer: when and where each case runs"]
        Orc["Orchestrator"]
        Orc --- Impl["local<br/>digitalhub-jobs<br/>digitalhub-hydra<br/>digitalhub-hera"]
    end
    subgraph CASE["Case layer: one model on one target"]
        Runner["run_case"] --> Prov["Provisioner"]
        Prov --> Dep["Deployment"]
    end
    subgraph RUN["Run layer: one benchmark"]
        BM["BenchmarkManager"]
        BM --> DL["DataLoader"]
        BM --> Inv["Invoker = ModelAdapter + Transport"]
        BM --> Ev["Evaluator"]
        BM --> MM["MetricsManager"]
    end
    Plan --> Orc
    Orc --> Runner
    Orc -. "case results" .-> Store
    Runner --> BM
    Inv -. "inference requests" .-> Dep
    MM -. "runtime metrics" .-> Dep
```

- The **run layer** knows nothing about platforms, profiles or deployments. It
  receives an invoker and metrics managers that are already connected to
  whatever they talk to, and measures the invoker against a dataset.
- The **case layer** gives the run layer something to measure, and takes it
  away afterwards. It is the only layer that sees both a `Deployment` and the
  run-layer components, so it builds the invoker and the metrics managers.
- The **orchestration layer** runs a plan. It decides the order of the cases,
  how many run at once, and where each one runs. It is an interface with
  several implementations, because teams schedule work in different ways.
- The **campaign layer** decides which cases exist and what is reported. It is
  the same whatever the orchestrator.

## 5. Run layer: one benchmark

### 5.1 Task

A task fixes the types that the other components must agree on, and names the
default evaluators.

```python
@dataclass(frozen=True)
class Task:
    name: str                       # "image-classification"
    domain: Literal["image", "audio"]
    input_type: type                # what a Sample carries as input
    reference_type: type            # what a Sample carries as ground truth
    prediction_type: type           # what an Invoker returns
    default_evaluators: tuple[str, ...]
    primary_metric: str             # the quality metric used in summaries
    work_unit: str                  # "image", "audio_second"
    parameters: Mapping[str, Any] = field(default_factory=dict)  # names and defaults
    aliases: tuple[str, ...] = ()   # older names that still resolve
```

The catalogue of section 15 defines eleven tasks across images and audio. Task
names and input and output shapes follow the
[task-inference](https://github.com/scc-digitalhub/task-inference) library.

Two tasks are implemented today:

| Task | Input | Reference | Prediction | Default evaluators | Primary metric |
| --- | --- | --- | --- | --- | --- |
| `image-classification` | RGB image | class indices in a label space | ranked labels with scores | `top-k` | `top1_accuracy` |
| `automatic-speech-recognition` | waveform and sampling rate | transcript text | transcript text | `wer` | `wer` |

`automatic-speech-recognition` is the task the current code calls
`text-transcription`; the old name stays as an alias.

**Variants.** A `Task` has one reference type and one primary metric. Where one
service is evaluated in several ways, each way is registered as a task of its
own, named `<task>/<variant>`:

| Registered task | Reference | Primary metric |
| --- | --- | --- |
| `image-segmentation/semantic` | one class per pixel | `miou` |
| `image-segmentation/instance` | one mask and class per object | `mask_map` |
| `image-segmentation/panoptic` | class per pixel and identity per object | `pq` |
| `audio-classification` | one class index | `top1_accuracy` |
| `audio-classification/multilabel` | a set of class indices | `map` |

The part before the slash names the service contract in `task-inference`. The
variant fixes the reference type, the evaluators and the primary metric. The
eleven tasks of the catalogue therefore give fourteen registered tasks. A spec
that names `image-segmentation` without a variant is rejected with the list of
variants.

**Compatibility.** A loader, an adapter and an evaluator each declare the set
of tasks they serve, as `tasks`. A name without a variant covers all its
variants: the task-level adapter for `image-segmentation` serves all three.
`BenchmarkManager` rejects a component that does not list the task of the
benchmark (M2.5). The `top-k` evaluator, for example, lists three tasks.

**Task parameters.** A task lists the parameters it accepts, with defaults. The
case sets their values (section 7.1). The adapter sends them with every
request, and the evaluators receive them too, because some change how a
prediction is scored.

**Work unit.** Each task names the unit its inputs are counted in. The loader
sets `Sample.work_units`: 1 for an image, the duration in seconds for audio.
The manager uses it to report speed in a form that can be compared across
inputs of different length (section 5.6).

### 5.2 Sample and DataLoader

The loader yields complete samples. Ground truth travels with the sample; no
component asks the loader for it later.

```python
@dataclass(frozen=True)
class Sample(Generic[InputT, RefT]):
    id: str
    input: InputT
    reference: RefT
    work_units: float = 1.0
    meta: Mapping[str, Any] = field(default_factory=dict)


class DataLoader(ABC, Generic[InputT, RefT]):
    tasks: ClassVar[frozenset[str]]

    def __init__(self, source: str, *, split: str | None = None,
                 max_samples: int | None = None, seed: int = 0,
                 **options: Any) -> None: ...

    def prepare(self) -> None:
        """Download or locate the data. Idempotent."""

    @property
    def info(self) -> DatasetInfo:
        """Identifier, revision, split, size, label space."""

    @abstractmethod
    def __iter__(self) -> Iterator[Sample[InputT, RefT]]:
        """Return a fresh iterator each time."""
```

Rules:

- Every loader has the same constructor shape, so it can be created from a name
  and options (section 9). `source` is a dataset identifier, a local path or a
  `store://` reference.
- Selection is seeded. The order is a seeded permutation, stratified by class
  when the loader knows the classes, and `max_samples` cuts it (M1.1). There is
  no separate shuffle switch.
- A loader is re-iterable. Two iterations with the same seed give the same
  samples in the same order.
- The loader does no model-specific work. Images stay at their original size;
  audio keeps its sampling rate.

### 5.3 Invoker: model adapter and transport

The invoker is the wrapper for one execution. It is split so that the same
model can be reached through different transports, and the same transport can
serve different models.

```python
@dataclass(frozen=True)
class Invocation(Generic[PredT]):
    prediction: PredT
    timings: Mapping[str, float]    # seconds: preprocess, request, postprocess
    request_bytes: int | None = None
    response_bytes: int | None = None


class Invoker(ABC, Generic[InputT, PredT]):
    def ready(self, timeout: float = 60.0) -> None: ...
    @abstractmethod
    def invoke(self, input: InputT) -> Invocation[PredT]: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class InferRequest:
    inputs: Mapping[str, np.ndarray]
    parameters: Mapping[str, Any] = field(default_factory=dict)


class ModelAdapter(ABC, Generic[InputT, PredT]):
    tasks: ClassVar[frozenset[str]]
    level: ClassVar[Literal["task", "tensor"]]

    def __init__(self, *, parameters: Mapping[str, Any], **options: Any) -> None: ...
    def bind(self, metadata: ModelMetadata) -> None:
        """Called once from ready: check tensor names, shapes and parameters."""
    def preprocess(self, input: InputT) -> InferRequest: ...
    def postprocess(self, outputs: Mapping[str, np.ndarray]) -> PredT: ...


class Transport(ABC):
    def ready(self, timeout: float) -> ModelMetadata: ...
    def infer(self, request: InferRequest) -> Mapping[str, np.ndarray]: ...
    def close(self) -> None: ...
```

`ComposedInvoker(adapter, transport)` is the standard invoker. It times the
three phases separately and returns them in `Invocation.timings`. A model that
does not fit the tensor boundary, such as a Hugging Face pipeline that does its
own preprocessing, implements `Invoker` directly and reports its own timings.

| Component | Examples |
| --- | --- |
| Model adapters | `task-inference` (task-level, one per task), `imagenet-224` (resize, centre crop, tensor names, label space), `whisper` (resampling, audio tensors, text output) |
| Transports | `open-inference-http`, `open-inference-grpc`, `local-huggingface` |

**Request parameters.** A request carries tensors and a parameter map. The
transport sends the map as the `parameters` of the Open Inference request,
which is where `task-inference` services read `top_k`, `threshold` or
`language`. The adapter fills it from the task parameters of the case.

**Adapter levels.** A served model exposes one of two contracts, and the
adapter matches it:

| Level | The service accepts | Preprocessing runs | Adapter |
| --- | --- | --- | --- |
| Task level | The task's own input: encoded image or audio bytes, plus request parameters | In the service | One generic adapter per task. It builds requests and parses responses with the input and output schemas of `task-inference`. |
| Tensor level | Model-specific tensors, for example `images` as `FP32 [1, 3, 224, 224]` | In the benchmark client | One adapter per model family, such as `imagenet-224`. |

A task-level service needs no model-specific client code, so adding a model is
configuration only. A model compiled with TVM is tensor level. The level is
recorded in the result, because it decides where preprocessing time is spent
(section 5.6).

Rules:

- `ready` fetches model metadata, passes it to `adapter.bind` and waits until
  the model answers. Nothing lazy happens inside a timed call (M1.2).
- The HTTP transport keeps one connection open and uses the binary tensor
  extension when the server supports it (M1.3).
- Arrays at the transport boundary are NumPy arrays. `torch` is needed only by
  components that run a model in process (M5.1).
- One request carries one sample. The inputs of `task-inference` are lists; the
  adapter sends a list of one.

**Label spaces.** A classifier and a dataset must agree on what class 217
means. A label space is a named, ordered list of classes, for example
`imagenet-1k`, with the canonical name and accepted aliases of each class. The
loader emits references as indices in the label space named in its `info`. The
adapter declares the label space of the model output. The two must match, or
the spec must supply a mapping.

Predictions and references are compared by index. The prediction of every
classification task is a ranked list of scored labels:

```python
@dataclass(frozen=True)
class ScoredLabel:
    index: int | None        # position in the label space; None when unresolved
    score: float
    label: str | None = None # the text the service returned
```

A tensor-level model returns indices directly. A task-level service returns
label text; the adapter resolves it through the names and aliases of the label
space and sets `index` to `None` when it finds no match. The evaluator counts
such a label as wrong and reports the share as `unmapped_label_rate`, so a
naming mismatch is visible and not a silent zero.

### 5.4 Evaluator

An evaluator is an accumulator. It takes in one prediction at a time and
computes its metrics once at the end. Many metrics need this: mean average
precision, panoptic quality and word error rate are computed over the whole
run, from boxes, masks and word counts, and are not averages of per-sample
numbers.

```python
@dataclass(frozen=True)
class MetricSpec:
    name: str
    unit: str
    higher_is_better: bool


@dataclass(frozen=True)
class MetricValue:
    value: float
    n: int                                       # samples the value rests on
    interval: tuple[float, float] | None = None  # 95% confidence interval


class Evaluator(ABC, Generic[PredT, RefT]):
    tasks: ClassVar[frozenset[str]]
    metrics: ClassVar[tuple[MetricSpec, ...]]

    def __init__(self, *, dataset: DatasetInfo, parameters: Mapping[str, Any],
                 **options: Any) -> None: ...

    @abstractmethod
    def update(self, sample: Sample[Any, RefT], prediction: PredT) -> None:
        """Take in one sample and its prediction."""

    @abstractmethod
    def compute(self) -> Mapping[str, MetricValue]:
        """Final metrics over everything taken in."""
```

| Evaluator | State kept by `update` | `compute` returns |
| --- | --- | --- |
| `top-k` | Counters: samples, top-1 hits, top-5 hits, unresolved labels | `top1_accuracy`, `top5_accuracy`, `unmapped_label_rate` |
| `classification-f1` | A class confusion matrix | `macro_f1` |
| `wer` | Totals of word errors and reference words; the sum of per-clip rates | `wer` (total errors over total words), `mean_sample_wer` |
| `coco-detection` | Predicted and reference boxes per image | `map`, `map_50`, `ar_100` |
| `semantic-segmentation` | A class confusion matrix over pixels | `miou`, `pixel_accuracy` |

Section 15.5 lists the evaluators for all tasks.

Rules:

- **One instance per run.** An evaluator is created for a run, with the dataset
  description and the task parameters, and is not reused.
- **One caller.** The manager calls `update` from one thread, in dataset order,
  once per scored sample. An evaluator needs no locking.
- **Small state.** An evaluator keeps the least its metric allows: counters, a
  confusion matrix, boxes, or run-length-encoded masks. It does not keep inputs
  or dense masks. Memory grows with the number of predictions only for the
  evaluators that need every prediction, and by a compact record each.
- **Failed samples are not scored.** A request that failed has no prediction
  and is not passed to `update`. `n` in each value says how many samples were
  scored.
- **Intervals where they exist.** A metric that is a share of samples, such as
  accuracy, reports a Wilson 95% interval. A top-1 accuracy of 0.81 on 500
  samples has the interval 0.77 to 0.84, which is the reason to state it.
  Metrics without a simple interval, such as mean average precision, report
  none.
- Evaluators take no loader or invoker. Several run in one benchmark.
  Task-specific and model-specific metrics are added by writing an evaluator,
  not by changing the manager.

### 5.5 MetricsManager

The metrics manager collects runtime metrics of the measured service and of the
device it runs on. It is not limited to CPU and memory: a benchmark requests
metrics by name, and any metric the source can provide is allowed.

```python
@dataclass(frozen=True)
class MetricRequest:
    name: str                                   # name in the result: "cpu", "power"
    query: str | None = None                    # source-specific selector; None for well-known names
    unit: str | None = None
    kind: Literal["gauge", "counter"] = "gauge"
    scope: Literal["service", "node"] = "service"
    combine: Literal["none", "sum", "avg", "max"] = "none"  # how several series become one
    summary: tuple[str, ...] = ("avg", "peak")  # avg, peak, min, p95, last
    derive: tuple[str, ...] = ()                # "energy", "energy_per_request"
    manager: str | None = None                  # which source to ask; None = first that can


@dataclass(frozen=True)
class MetricSeries:
    name: str
    unit: str
    scope: str
    source: str                                 # the manager that produced it
    labels: Mapping[str, str]                   # what distinguishes this series
    points: Sequence[tuple[float, float]]       # (timestamp, value)
    summary: Mapping[str, float]
    status: Literal["ok", "empty", "failed"] = "ok"
    reason: str | None = None


class MetricsManager(ABC):
    name: ClassVar[str]

    def supports(self, name: str) -> bool:
        """Whether a well-known name can be served without a query."""

    def start(self, metrics: Sequence[MetricRequest]) -> None:
        """Begin sampling, for sources that are not recorded elsewhere."""

    @abstractmethod
    def collect(self, window: TimeWindow,
                metrics: Sequence[MetricRequest]) -> Sequence[MetricSeries]: ...

    def stop(self) -> None: ...
```

A manager is connected to what it measures when it is created. The case layer
creates it from the `Deployment` (section 6.3), so `collect` takes no
deployment and the run layer never sees one. `start` and `stop` exist for
sources that must be sampled while the benchmark runs, such as the local
process. Sources that record on their own, such as Core and Prometheus, do
nothing in them.

A benchmark may have several managers. Each request goes to the manager named
in it, or to the first one that supports the name.

**Well-known names.** A few names have a fixed meaning and unit, so results
from different sources stay comparable. Each manager maps them to its own
source.

| Name | Unit | Usual scope | Meaning |
| --- | --- | --- | --- |
| `cpu` | cores | service | CPU in use |
| `memory` | bytes | service | Working-set memory |
| `gpu_utilization` | ratio | node | Share of time the GPU is busy |
| `gpu_memory` | bytes | node | GPU memory in use |
| `power` | W | node | Electrical power drawn by the device |
| `temperature` | °C | node | Device temperature |
| `network_rx`, `network_tx` | bytes/s | service | Network traffic of the service |

Any other name is a custom metric. It needs a `query` and a `unit`, and it is
reported exactly like a well-known one.

**Implementations.**

| Manager | Source | Metrics |
| --- | --- | --- |
| `local-process` | Samples the current process with `psutil` between `start` and `stop`. Used with in-process models. | `cpu`, `memory` (M3.3) |
| `dhcore` | Core resource metrics of the serve run it was created for. | `cpu`, `memory`, and the other series Core returns, by their Core name (M2.10, M3.6) |
| `prometheus` | The HTTP API of a Prometheus server. | Any metric, selected by a PromQL query (M3.9) |
| `mockup` | A fixed file, for tests. | Whatever the file holds |

**Rules.**

- **Scope is recorded.** A `service` metric is selected by the identifiers of
  the deployment. A `node` metric covers the whole device, including other
  workloads, so it is trustworthy only while one case runs on that device
  (section 7.3).
- **Each metric fails alone.** A metric that cannot be collected is returned
  with status `failed` or `empty` and a reason. The benchmark and the other
  metrics are unaffected (M1.5).
- **The window is in the source's time.** The benchmark takes its window from
  the driver's clock, which may differ from the cluster's. A remote manager
  reads the time of its source once, shifts the window by the difference, and
  reports the offset (M3.6, M3.9).
- **Collection waits for the source.** The manager waits until the source has a
  point at or after the end of the window, or a timeout expires. The number of
  points is reported with every summary (M1.6).
- **Counters are differentiated over the exact window.** For a `counter` the
  manager reads the raw values and computes the rate itself, between the points
  inside the window. Its average is the increase over the window divided by the
  window length. A server-side `rate()` over a fixed range would mix time
  before the run into a short window.
- **Several series stay apart unless combined.** A query may return several
  series, for example one per GPU. Each is kept with its labels. With `combine`
  set they are reduced to one, and the entry says how many were combined. The
  built-in `cpu` and `memory` sum the containers of the service.
- **An idle baseline is optional.** With `idle_baseline_s` set in the load
  configuration, the same metrics are collected over an idle window before
  warm-up and reported as the `baseline` of each entry, so the idle draw of a
  device can be subtracted (M3.10).
- **Derived metrics are computed from collected ones.** `energy` is the
  integral of `power` over the measurement windows, in joules.
  `energy_per_request` divides it by the number of completed requests.

**Core units.** Core labels its CPU series `seconds`. The values are CPU
seconds per second, that is cores, and not a growing counter: those in the
fixture of this repository are of the order of 0.0002. The `dhcore` manager
reports them as `cores`.

#### Prometheus manager

Prometheus is the general source: whatever an exporter on the cluster
publishes can become a benchmark metric without new code.

- **Configuration:** server URL, credentials, step, timeout.
- **Call:** a range query over the measurement window. The response is a
  matrix of series; `examples/json/prometheus_metrics.json` in this repository
  is such a response.
- **Queries are PromQL templates.** Placeholders are written `$name`, because
  PromQL uses braces itself. The manager fills `$run_id` and `$project` from
  the deployment it was created for, `$profile` from the target, and
  `$namespace`, `$pod` and `$node` from discovery.
- **Discovery runs first.** One query lists the label sets of the deployment's
  series. It tells the manager which namespace, pod and node host the service:

  ```text
  group by (namespace, pod, node) (dhcore_container_memory_working_set_bytes{dhcore_run="$run_id"})
  ```

- **Built-in queries** serve the well-known names on DigitalHub. They use the
  series and the `dhcore_run` label visible in the fixtures of this repository.
  The CPU series is a counter of CPU seconds; differentiated, it gives cores.

  ```text
  cpu     counter  dhcore_container_cpu_usage_seconds_total{dhcore_run="$run_id"}
  memory  gauge    dhcore_container_memory_working_set_bytes{dhcore_run="$run_id"}
  ```

What else can be collected depends on the exporters installed on the cluster.
The examples below name metrics of common exporters; the names and labels must
be checked on the target cluster.

| Metric | Possible source | Example query |
| --- | --- | --- |
| `gpu_utilization` | NVIDIA DCGM exporter | `avg(DCGM_FI_DEV_GPU_UTIL{node="$node"}) / 100` |
| `power` | An external power meter on each device, with its readings exported to Prometheus | `<meter series>{device="$node"}` |
| Server-side inference time | The model server's own metrics, when the serving runtime exports them | runtime-specific |

Two uses justify the effort. Power gives the energy per inference that the
deployment indicator needs. Server-side timings separate the time spent in the
model from the time spent on the network.

Power is measured by an external meter on each device (M3.10). A meter covers
the whole device, including its power supply and every other workload. The idle
baseline is therefore needed to tell what a model adds.

### 5.6 BenchmarkManager

The manager orchestrates one benchmark and returns one run result.

```python
class BenchmarkManager:
    def __init__(self, task: Task, loader: DataLoader, invoker: Invoker,
                 evaluators: Sequence[Evaluator], *,
                 metrics_managers: Sequence[MetricsManager] = (),
                 metrics: Sequence[MetricRequest] = (),
                 load: LoadConfig = LoadConfig()) -> None: ...

    def run(self) -> RunResult: ...
```

It runs these phases in order:

1. **Ready.** `loader.prepare()`, `invoker.ready()`, and `start` on every
   metrics manager. `prepare` is idempotent; inside a case the dataset is
   already prepared before the service is deployed (section 6.3).
2. **Baseline.** Optional. Nothing is sent for `idle_baseline_s`, and the
   window is kept for the metrics managers.
3. **Warm-up.** A configured number of requests. The latency of the very first
   one is kept as `first_request_s`; the rest are discarded.
4. **Measure.** Each sample is invoked. Timings come from the invocation; the
   manager adds the wall-clock window. Predictions of the first pass over the
   dataset are kept for scoring.
5. **Collect.** The metrics managers are asked for the requested metrics over
   the window, and derived metrics are computed.
6. **Score.** The kept predictions are passed to the evaluators, which then
   compute their metrics.
7. **Summarise.** Latency statistics, speed figures and error rate are
   computed, and the metrics managers are stopped.

Phases 4 and 5 form a **round**. With `repeats` above 1 they run again on the
same service, after `cooldown_s` of idle time.

```python
@dataclass(frozen=True)
class LoadConfig:
    warmup: int = 0
    pattern: Literal["sequential", "concurrent"] = "sequential"
    concurrency: int = 1                  # workers of the concurrent pattern
    min_duration_s: float | None = None   # repeat the dataset until reached
    repeats: int = 1                      # rounds on one deployment
    cooldown_s: float = 0.0               # idle time between rounds
    idle_baseline_s: float = 0.0          # idle window measured before warm-up
    scoring: Literal["deferred", "inline"] = "deferred"
    request_timeout_s: float = 60.0
    max_error_rate: float = 0.5           # stop early above this
    min_requests_before_abort: int = 20   # ... once this many requests are done
```

**Scoring.**

- **Only the first pass is scored.** With `min_duration_s` the dataset is sent
  several times. Quality is computed on the first complete pass of the first
  round, so every sample counts once and identifiers stay unique. Later passes
  and rounds feed timing only.
- **Scoring is deferred.** By default the evaluators run after the last round,
  so their cost is outside every measurement window. Predictions of one pass
  are held in memory until then.
- **Inline scoring is the exception.** Where the predictions of a pass do not
  fit in memory, `scoring: inline` scores each prediction right after its
  request. The time is outside the request timing but inside the window; it
  shows up in `client_share` below.
- **A failed sample is not scored.** `scored_samples` says how many were. Two
  cases are comparable in quality only when they scored the same samples.

**What the numbers mean.** Timing figures come in two groups: what one request
sees, and what the device achieves.

Per request:

- `request` time is measured around `Transport.infer` only. It is the latency a
  client of the service sees, including the network between driver and service.
- `preprocess` and `postprocess` times are client-side costs. They are reported
  but kept out of the request latency.
- `end_to_end` time is the sum of the three. With a task-level adapter the
  service does the preprocessing, so it is inside `request`; with a
  tensor-level adapter it is in `preprocess`. Compare `request` only between
  cases of the same adapter level, and `end_to_end` otherwise.
- `time_per_unit` is the sum of request times divided by the sum of work units:
  seconds per image, or per second of audio. For audio it is the real-time
  factor (`rtf`). It describes one stream of requests and stays
  meaningful at any concurrency.
- Latency is reported as count, mean, p50, p95, p99, minimum and maximum.

Per device, always with the concurrency they were measured at:

- `throughput` is completed requests divided by the wall-clock length of the
  measurement windows.
- `work_rate` is the sum of work units divided by the same length: images per
  second, or audio seconds per second. It is not computed from request times,
  which add up to several times the window under concurrency.
- `client_share` is the share of the window that the driver spent outside
  requests, on preprocessing, bookkeeping and inline scoring. When it is high,
  the driver limited throughput and work rate, not the service. In the
  sequential pattern both figures are the capacity at concurrency 1 and always
  include this share.

Reliability:

- With `repeats`, the result lists the figures of each round. Latency
  statistics are pooled over all rounds, and the spread between rounds is
  reported for the mean latency, throughput and each runtime metric.
- A failed request is recorded with its sample identifier and error type, and
  counts in `error_rate`. The run stops early only when the rate exceeds
  `max_error_rate` after `min_requests_before_abort` requests, so a dead
  service ends the case quickly and a few bad samples do not (M1.7).

## 6. Case layer: one model on one target

### 6.1 Target and Deployment

```python
@dataclass(frozen=True)
class Target:
    profile: str                          # platform hardware profile
    arch: str | None = None               # compile architecture, e.g. "arm64"
    resources: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class Deployment:
    endpoint: str                         # where the invoker sends requests
    protocol: Literal["http", "grpc", "local"]
    model_name: str                       # served model name
    target: Target
    provider: str                         # "digitalhub", "static", "local"
    handle: Mapping[str, str]             # provider identifiers: project, run_id
    resource: Any = None                  # in-process model, for protocol "local"
```

A `Deployment` carries every identifier later steps need. Nothing is recovered
by parsing a URL (M3.1). `resource` is how a model loaded in process reaches
its transport; it is never written to a result.

### 6.2 Provisioner

```python
class Provisioner(ABC):
    def prepare(self, model: ModelRef, target: Target) -> PreparedModel:
        """Build and compile for the target, or find what already exists."""

    @abstractmethod
    def deploy(self, prepared: PreparedModel, target: Target, *,
               labels: Mapping[str, str]) -> ContextManager[Deployment]:
        """Start the service, wait until it is ready, yield it, stop it on exit."""

    def metrics_manager(self, deployment: Deployment) -> MetricsManager | None:
        """The default runtime-metrics source, connected to this deployment."""

    def sweep(self, campaign: str) -> Sequence[Mapping[str, str]]:
        """Stop services left by interrupted cases of the campaign."""
```

**Preparation is idempotent by lookup.** `prepare` first looks for its own
earlier output and builds only what is missing. The output is named from the
model reference, the architecture and a hash of the build settings, so the
lookup works across processes and platform jobs, where a cache in memory would
not. The orchestrator runs each preparation once, before the cases that need it
(section 7.3). `run_case` calls `prepare` again, which then only looks the
output up, so a case also runs on its own (M3.5).

**Teardown has two lines of defence.**

- `deploy` is a context manager. Teardown runs on normal exit, on an exception
  and on interruption. This is the only place a service is stopped in normal
  operation (M3.8).
- A context manager does not run when the process is killed or the machine
  loses its connection. Every service is therefore started with labels: the
  tool name, the campaign and the case identifier. `sweep` finds the services
  of a campaign by those labels and stops the ones no running case owns. The
  campaign command calls it before a plan is submitted and after it ends, and
  a cleanup command calls it on request (M3.11).

| Provisioner | `prepare` | `deploy` | Metrics |
| --- | --- | --- | --- |
| `local` | Nothing | Loads the model in process and yields it as `resource` of a `local` deployment | `local-process` |
| `static` | Nothing | Yields the given URL; stops nothing | None, or one configured in the spec |
| `digitalhub` | Nothing | Copies the serve run named for the model, with the target profile; stops it on exit | `dhcore` |
| `digitalhub-tvm` | `tvm+build`, then `tvm+compile` for the architecture, unless the compiled model exists | Starts `tvm+serve` with the compiled model on the target profile; stops it on exit | `dhcore` |

### 6.3 Case lifecycle

`run_case(case, provisioner)` composes the two layers and always returns a
result, with status `ok`, `failed` or `skipped` and a reason. It works in this
order:

1. Create the loader and prepare the dataset. A dataset problem is found
   before anything is deployed.
2. Prepare the model for the target.
3. Deploy, and wait until the service is ready.
4. Build the invoker and the metrics managers from the case and the
   `Deployment`. This is the first moment an endpoint exists.
5. Run the benchmark.
6. Leave the deployment context, which stops the service.

```mermaid
sequenceDiagram
    participant R as run_case
    participant P as Provisioner
    participant S as Model service
    participant B as BenchmarkManager
    participant M as MetricsManager
    R->>R: create loader, prepare dataset
    R->>P: prepare(model, target)
    R->>P: deploy(prepared, target, labels)
    P->>S: start and wait until ready
    P-->>R: Deployment
    R->>R: build invoker and metrics managers
    R->>B: run()
    B->>M: start
    loop warm-up
        B->>S: infer (discarded)
    end
    loop each round
        B->>S: infer, for every sample
        B->>M: collect(window)
        M-->>B: runtime metrics
    end
    B->>B: score kept predictions
    B-->>R: RunResult
    R->>P: leave context
    P->>S: stop
```

The invoker is built in step 4 from the model entry of the case:

- By default it is a `ComposedInvoker` of the named adapter and a transport.
  The transport follows the protocol of the deployment unless the case names
  one, and is created with the `Deployment`, from which it takes the endpoint,
  the served model name or the in-process `resource`.
- A model entry that names an `invoker` gets that invoker, created with the
  `Deployment` in the same way.

`run_case` wraps the `RunResult` in a `CaseResult`. It adds what the run layer
cannot know: the case, the deployment, the driver, and the lifecycle timings.
Time to ready and the first-request latency are kept, because cold start
matters on edge devices.

The service of one case exists only while that case runs. Services of other
cases are not kept alive on the same device during a measurement.

## 7. Campaign layer: many models, many profiles

### 7.1 Spec

One file describes a campaign. Every component is named, not imported.

```yaml
name: edge-classification           # campaign identifier; names the result directory
task: image-classification
parameters: {top_k: 5}              # task parameters; defaults come from the task

dataset:
  loader: imagenette160
  source: .cache/imagenette160      # or store://<project>/artifact/...
  split: val
  max_samples: 500
  seed: 0

models:
  - name: yolo26n-cls
    source: store://<project>/model/onnx/yolo26n-cls:<id>
    format: onnx
    adapter: imagenet-224           # or `invoker: <name>` for a model with its own
    adapter_options: {}
    transport: open-inference-http  # optional; default follows the deployment
    served_name: yolo26n-cls
    runtimes: [tvm]                 # optional; default is every runtime below

targets:
  - profile: raspberrypi5
    arch: arm64_pi5
    resources: {cpu: "1", mem: 512Mi}
  - profile: jetson-orin
    arch: arm64

load:                               # one setting, or a list of settings
  - warmup: 20
    pattern: sequential
    min_duration_s: 120
    repeats: 3
    cooldown_s: 30
    idle_baseline_s: 30
  - warmup: 20
    pattern: concurrent
    concurrency: 4
    min_duration_s: 120

evaluators: [top-k]                 # optional; defaults come from the task

metrics:
  managers:                         # optional; the provisioner supplies a default
    - kind: prometheus
      url: https://<prometheus host>
      credentials: {secret: PROMETHEUS_TOKEN}
      step: 15s
  collect:
    - cpu                           # well-known names need no query
    - memory
    - name: power
      scope: node
      unit: W
      query: 'sum(<power series>{node="$node"})'
      derive: [energy, energy_per_request]

runtimes:                           # named ways to serve a model
  tvm:
    provisioner: digitalhub-tvm
    project: <project>
    access: port-forward            # direct | port-forward | host-rewrite | in-cluster
    build: {}                       # settings of the TVM build step
    compile: {}                     # settings of the TVM compile step
  # onnxruntime:
  #   provisioner: digitalhub       # copies an existing serve run of the model
  #   project: <project>

orchestrator:
  # local | digitalhub-jobs | digitalhub-hydra | digitalhub-hera
  kind: local
  max_parallel: 1
  # driver_profile: <profile>       # in the platform: where benchmark jobs run

cluster:                            # optional
  file: json/cluster.json
  profiles: {jetson-orin: JetsonOrin, raspberrypi5: RaspberryPi5}
  targets: {arm64: arm, arm64_pi5: arm}

matrix:                             # optional; default is every model on every target
  exclude: []                       # e.g. [{model: <name>, runtime: <name>, profile: <profile>}]

output:
  dir: results/
  sinks: []                         # extra destinations, e.g. [digitalhub]
```

Each field ends in one place:

| Spec field | Becomes |
| --- | --- |
| `name` | The campaign identifier and the result directory |
| `task` | The `Task` looked up in the registry |
| `parameters` | The `parameters` argument of the adapter and of every evaluator |
| `dataset.loader` | The loader class |
| `dataset.source`, `split`, `max_samples`, `seed` | The loader constructor arguments of the same names |
| other `dataset` keys | Loader `options` |
| `models[].source`, `format` | The `ModelRef` given to `Provisioner.prepare` |
| `models[].adapter`, `adapter_options` | The adapter class and its `options` |
| `models[].transport` | The transport class; by default chosen from `Deployment.protocol` |
| `models[].invoker` | An invoker class, in place of adapter and transport |
| `models[].served_name` | `Deployment.model_name` |
| `models[].runtimes` | The serving runtimes of the model. An entry is a name, or `{name, serve_run}` for a runtime that copies an existing serve run of the model. |
| `targets[]` | A `Target` |
| `load` | One `LoadConfig` per entry |
| `evaluators` | Evaluator classes; an entry may be a name or `{name, options}` |
| `metrics.managers[]` | Metrics managers, each created with the `Deployment` |
| `metrics.collect[]` | `MetricRequest` values |
| `runtimes.<name>` | A provisioner class and its constructor arguments |
| `orchestrator` | The orchestrator class, and the limits written into the plan (section 7.3) |
| `cluster` | The cluster check and the name translation of section 7.5 |
| `output` | The result store and extra sinks |

The spec is validated before anything is deployed. Errors name the path of the
offending field (M4.2).

**Cluster check.** `json/cluster.json` describes the nodes for the deployment
indicator. It names profiles and compute targets differently from the
platform: `JetsonOrin` and `arm` there, `jetson-orin` and `arm64` here. The
`cluster` section maps one vocabulary to the other. With it, every target
profile must map to a node, and its architecture to one of the node's targets
(M4.8).

A node entry also gets an optional `count`: the number of devices that share
the profile, one when absent. The deployment indicator uses it to check that
the replicas of a deployment fit. A count above one is also the case in which
the device key of section 7.3 becomes the node.

### 7.2 Matrix and case identity

Cases are the product of four dimensions, minus exclusions, plus per-case
overrides:

| Dimension | Spec section | Default |
| --- | --- | --- |
| Model | `models` | — |
| Serving runtime | `runtimes`, narrowed per model by `models[].runtimes` | Every runtime of the spec |
| Target | `targets` | — |
| Load setting | `load` | One sequential setting |

A resource configuration is a target: one profile may be listed several times
with different `resources`. An exclusion may name any of the dimensions.

The product grows quickly: two models on two runtimes, three targets and two
load settings are 24 cases, each with its own deployment. A spec should list
only the combinations whose results will be used.

A case is **fully resolved** before it gets an identifier: defaults are filled
in, and names are replaced by the component and its options. The identifier is
a hash of that resolved case. It covers everything that can change a result:

- the task and its parameters;
- the model reference, the adapter or invoker with options, the transport;
- the target;
- the dataset settings, including seed and options;
- the load settings;
- the evaluators with their options, and the requested metrics;
- the serving runtime: provisioner kind, build settings and access path.

It leaves out what cannot: credentials, output settings, and the orchestrator
with its limits. The access path is covered, so a case measured from a laptop
and the same case measured inside the cluster have different identifiers. The
resolved case is stored in the result, so a reader sees what an identifier
stands for. The same spec always yields the same identifiers, which is what
makes resume safe (M4.3).

### 7.3 Orchestration layer

The campaign layer says what must run. The orchestration layer decides when and
where. The two meet in a plan.

```python
@dataclass(frozen=True)
class Preparation:
    key: str                              # model, serving runtime, architecture
    model: ModelRef
    runtime: str                          # name of the serving runtime
    target: Target
    needed_by: tuple[str, ...]            # case identifiers


@dataclass(frozen=True)
class CampaignPlan:
    campaign: str
    cases: tuple[BenchmarkCase, ...]      # resolved; only those still to run
    preparations: tuple[Preparation, ...]
    device_of: Mapping[str, str]          # case identifier -> device key
    max_parallel: int = 1
    driver_profile: str | None = None


class Orchestrator(ABC):
    name: ClassVar[str]

    def check(self, plan: CampaignPlan) -> Sequence[str]:
        """Reasons this orchestrator cannot run the plan. Empty if it can."""

    @abstractmethod
    def submit(self, plan: CampaignPlan) -> CampaignHandle:
        """Start the campaign. May return before it ends."""

    @abstractmethod
    def wait(self, handle: CampaignHandle,
             timeout: float | None = None) -> CampaignStatus: ...

    @abstractmethod
    def collect(self, handle: CampaignHandle) -> Iterator[CaseResult]:
        """Results of the finished cases, wherever they were written."""

    def cancel(self, handle: CampaignHandle) -> None: ...
```

`device_of` carries the lock: two cases with the same device key must not
overlap. The key is the profile, because one profile is one device today.
Every result records the node, so the key can become the node if a profile
later covers several (M6.3).

A `CampaignHandle` is plain data: the orchestrator name, the campaign and the
platform identifiers of what was submitted. It is kept in `campaign.json`, so a
campaign submitted from one machine can be waited for and collected from
another.

**The contract.** Results must not depend on the orchestrator, so every
implementation honours the same six rules:

1. Each case of the plan runs once, through the case runner, with the resolved
   case unchanged. The case runner is `run_case` locally and the benchmark
   function in the platform (section 10.5).
2. Cases with the same device key never overlap.
3. Each preparation runs once and ends before the first case that needs it
   starts.
4. At most `max_parallel` cases run at once.
5. A failed case does not stop the others. `run_case` helps: it returns a
   failed result and does not raise.
6. Every result can be read back through `collect`.

The rules are written as a test suite that any orchestrator is run against
(M4.4).

**What stays outside.** An orchestrator computes no identifier and writes no
report. Validation, matrix expansion, case identity, resume, the orphan sweep,
the result store and the reducers belong to the campaign layer and run the same
way for every orchestrator. Resume is part of planning: the plan holds only the
cases without an `ok` result.

**Implementations.**

| Orchestrator | Mechanism | A case runs in | Devices kept exclusive by | Roadmap |
| --- | --- | --- | --- | --- |
| `local` | Built-in scheduler with the `subprocess` executor | A fresh local process | A lock per device key | M4.4 |
| `digitalhub-jobs` | Built-in scheduler with the `digitalhub-job` executor | A `python+job` run | A lock per device key | M6.2 |
| `digitalhub-hydra` | Sweeps of the DigitalHub Hydra runtime | A `hydra+subtask` run | One serial sweep per device key | M6.7 |
| `digitalhub-hera` | A generated Hera workflow | A `python+job` step | Chaining the cases of a device key | M6.8 |

Section 10.6 describes the three platform orchestrators. A team with another
mechanism writes its own `Orchestrator`.

**The built-in scheduler.** `local` and `digitalhub-jobs` share one scheduler
and differ in the executor that runs a case:

```python
class Executor(ABC):
    @abstractmethod
    def run(self, case: BenchmarkCase) -> CaseResult: ...
```

The scheduler holds a lock per device key, calls `Provisioner.prepare` for each
preparation before releasing its cases, and records a failed case without
stopping. `max_parallel` defaults to 1. With the `subprocess` executor,
parallel cases still share the driver machine's CPU and network, which shows in
client-side latency. The number of cases running together is written to each
result.

**Exclusivity is also checked.** The orchestrators enforce rule 2 in different
ways, and a plan can be submitted twice by mistake. The case runner therefore
looks, while its service runs, for another service on the same device that
carries the tool's labels (section 6.2). When it finds one, the result is
marked `device_shared`, and reports leave it out unless asked (M6.3).

### 7.4 Result store and resume

```text
results/<campaign>/
    campaign.json            # spec snapshots, orchestrator handle, case index
    cases/<case-id>.json     # one CaseResult per case
    reports/
        results.csv          # the results table: one row per case
        model-<name>.json    # summary per model, after json/model_schema.json
        comparison.md        # the same figures, for people
```

The campaign identifier is the `name` of the spec. Running a spec again writes
to the same directory.

- With resume, a case whose result has status `ok` is left out of the plan.
  Failed cases are retried only on request (M4.5).
- Platform orchestrators leave results in the platform. `collect` copies them
  into the store, so reports are built the same way for every orchestrator.
- Because results are keyed by case identifier, a spec that gains a model or a
  target runs only the new cases.
- A result whose case the current spec no longer generates stays in the store
  and is left out of the reports.

The store is the file sink: it has the same `write(result)` interface as the
other sinks.

### 7.5 Reports

Reducers turn case results into documents for people and for other components
(M4.6, M4.9).

**Results table.** One row per case, one column per dimension and per figure:

- identity: campaign, case identifier, status, date;
- dimensions: task, model and its version, serving runtime, profile,
  architecture, resources, load pattern and concurrency, dataset, task
  parameters;
- figures: every quality metric with its interval, the latency statistics,
  time per work unit, throughput, work rate, error rate, the summary of every
  runtime metric with its baseline, and the lifecycle timings.

Values are numbers in base units: seconds, bytes, watts, joules. The columns of
the dimensions and of the technical figures are fixed; quality and custom
runtime metrics add columns named after the metric. Failed cases are rows too,
with their status, so a missing combination is visible.

The table is the input for everything that filters or compares: the
deployment indicator, the comparison document and the views of the platform
extension. In a campaign directory it is `results.csv`; in the platform it is
logged as a dataitem of kind `table` (M6.4).

**Model summary.** `model-<name>.json` follows `json/model_schema.json`. It has
one `testbed` entry per case with status `ok`; entries of the same profile
differ in `params`.

| `model.json` field | Schema type | Source in the case result | Written as |
| --- | --- | --- | --- |
| `type` | string | `case.model.format` | upper case: `ONNX` |
| `task` | string | `case.task` | as is |
| `testDataset` | string | `case.dataset.loader`, `dataset.revision` | `<loader>@<revision>` |
| `testbed[].profile` | string | `case.target.profile` | cluster name: `JetsonOrin` |
| `testbed[].target` | string | `case.target.arch` | cluster name: `arm` |
| `testbed[].service` | string | `deployment.handle.run_id`, or the endpoint when there is no run | as is |
| `testbed[].params` | object | `case.parameters`, serving runtime, adapter and its options, load pattern and concurrency | object |
| `testbed[].resources` | object | `case.target.resources` | object; empty when none |
| `avgInferenceTime` | string | `run.latency.request.mean` | milliseconds: `21ms` |
| `avgThroughput` | number | `run.throughput` | requests per second |
| `avgInputSize` | string | mean of `request_bytes` | bytes: `602112B` |
| `avgMemory` | string | `memory` entry, `summary.avg` | megabytes of 10⁶ bytes: `412MB` |
| `avgConsumption` | string | `power` entry, `summary.avg` | watts: `6.4W`; left out when no power metric was collected |
| `avgAccuracy` | number | the primary metric, when it is a share where higher is better | left out otherwise, for example for `wer` |
| `quality` (new) | object | the primary metric | name, value, unit, direction, interval |
| `schemaVersion` (new) | string | — | version of the document |

Profile and target names are translated with the `cluster` section of the
spec, so the indicator can join `model.json` with `cluster.json`.

The mapping needs three changes to `json/model_schema.json`. They are decided;
the deployment indicator adopts them with the handoff (M4.6, M6.5):

- `avgConsumption` and `avgAccuracy` become optional. Today both are required,
  although power is not always measured and not every task has an accuracy.
- A `quality` object is added, so tasks whose primary metric is not an
  accuracy, or where lower is better, can be reported.
- A `schemaVersion` field is added.

## 8. Result model

One case produces one self-describing document. `CaseResult` wraps the
`RunResult` of the run layer. Values below are illustrative: three rounds of
120 seconds, each repeating a 500-sample dataset.

```json
{
  "schema_version": "2.0",
  "campaign": "edge-classification",
  "case_id": "3f9a1c0e52b7",
  "status": "ok",
  "case": {
    "task": "image-classification",
    "parameters": {"top_k": 5},
    "model": {"name": "yolo26n-cls", "source": "store://<project>/model/onnx/yolo26n-cls:<id>", "format": "onnx",
              "adapter": "imagenet-224", "adapter_level": "tensor", "transport": "open-inference-http"},
    "dataset": {"loader": "imagenette160", "source": ".cache/imagenette160", "split": "val", "max_samples": 500, "seed": 0},
    "target": {"profile": "jetson-orin", "arch": "arm64"},
    "load": {"pattern": "sequential", "concurrency": 1, "warmup": 20, "min_duration_s": 120,
             "repeats": 3, "cooldown_s": 30, "idle_baseline_s": 30, "scoring": "deferred"},
    "evaluators": [{"name": "top-k"}],
    "metrics": ["cpu", "memory", {"name": "power", "scope": "node", "derive": ["energy", "energy_per_request"]}],
    "runtime": {"name": "tvm", "provisioner": "digitalhub-tvm", "access": "port-forward"}
  },
  "dataset": {"revision": "<revision>", "label_space": "imagenet-1k", "samples": 500},
  "deployment": {"provider": "digitalhub", "protocol": "http", "handle": {"project": "<project>", "run_id": "<run id>"},
                 "node": "<node>", "device_shared": false},
  "driver": {"location": "external", "orchestrator": "local", "node": null, "parallel_cases": 1},
  "lifecycle": {"prepare_s": 2.1, "deploy_s": 48.2, "first_request_s": 0.94},
  "run": {
    "requests": 14251,
    "scored_samples": 500,
    "quality": {
      "top1_accuracy": {"value": 0.81, "n": 500, "interval": [0.773, 0.842]},
      "top5_accuracy": {"value": 0.95, "n": 500, "interval": [0.927, 0.966]},
      "unmapped_label_rate": {"value": 0.0, "n": 500}
    },
    "latency": {
      "request": {"count": 14251, "mean": 0.0210, "p50": 0.020, "p95": 0.027, "p99": 0.034, "min": 0.018, "max": 0.051},
      "preprocess": {"count": 14251, "mean": 0.004},
      "postprocess": {"count": 14251, "mean": 0.0002},
      "end_to_end": {"count": 14251, "mean": 0.0252}
    },
    "time_per_unit": {"unit": "s/image", "value": 0.0210},
    "throughput": 39.6,
    "work_rate": {"unit": "image/s", "value": 39.6},
    "client_share": 0.17,
    "errors": {"count": 0, "rate": 0.0, "samples": []},
    "rounds": [
      {"window": {"from": 1796380000.0, "to": 1796380120.0}, "requests": 4752, "request_mean": 0.0210, "throughput": 39.6},
      {"window": {"from": 1796380150.0, "to": 1796380270.0}, "requests": 4731, "request_mean": 0.0211, "throughput": 39.4},
      {"window": {"from": 1796380300.0, "to": 1796380420.0}, "requests": 4768, "request_mean": 0.0209, "throughput": 39.7}
    ],
    "spread": {
      "request_mean": {"min": 0.0209, "max": 0.0211},
      "throughput": {"min": 39.4, "max": 39.7}
    },
    "runtime_metrics": [
      {"name": "cpu", "unit": "cores", "scope": "service", "source": "dhcore", "labels": {"pod": "<pod>"},
       "status": "ok", "points": 24, "summary": {"avg": 0.72, "peak": 0.98}, "baseline": {"avg": 0.01}},
      {"name": "memory", "unit": "bytes", "scope": "service", "source": "dhcore", "labels": {"pod": "<pod>"},
       "status": "ok", "points": 24, "summary": {"avg": 412000000, "peak": 431000000}, "baseline": {"avg": 398000000}},
      {"name": "power", "unit": "W", "scope": "node", "source": "prometheus", "labels": {"node": "<node>"},
       "status": "ok", "points": 24, "clock_offset_s": -0.4, "summary": {"avg": 6.4, "peak": 7.9}, "baseline": {"avg": 3.1}},
      {"name": "energy", "unit": "J", "scope": "node", "source": "derived", "labels": {"node": "<node>"},
       "status": "ok", "summary": {"value": 2304.0}},
      {"name": "energy_per_request", "unit": "J", "scope": "node", "source": "derived", "labels": {"node": "<node>"},
       "status": "ok", "summary": {"value": 0.162}}
    ],
    "series": null
  },
  "environment": {"task_benchmark": "0.2.0", "started_at": "2026-12-07T10:00:00Z"}
}
```

For an image task one request is one work unit, so `work_rate` equals
`throughput`. They differ for audio.

Design rules:

- A result holds the resolved case its identifier was computed from. Two
  results can be compared without knowing how they were produced.
- Every figure states what it rests on: the number of requests, of scored
  samples, of metric points, and of rounds.
- A failure is data. `status`, `errors` and the `status` of each runtime metric
  say what went wrong; a missing section is never silent.
- Runtime metrics are a list, not a map. One name may give several entries,
  for example one per GPU, told apart by their labels. Each entry carries its
  unit, scope and source, so a reader needs no knowledge of the configuration.
- Raw series are optional (`series`), because they dominate the file size.
- The schema is versioned (M2.7).

## 9. Component initialization

Components are created by name, never imported by the caller. This is what
lets one spec, one command-line tool and one platform job build the same
benchmark.

```python
from task_benchmark.core.registry import create

loader = create("data_loader", "imagenette160", source=".cache/imagenette160", split="val")
loader = create("data_loader", "my_package.loaders:MyLoader", source="...")
```

- The registry is a table per component kind, from a name to the import path
  of a class. The kinds are `task`, `data_loader`, `model_adapter`,
  `transport`, `invoker`, `evaluator`, `metrics_manager`, `provisioner`,
  `orchestrator`, `executor` and `sink`.
- Wherever a name is expected, an import path of the form `package.module:Class`
  is accepted too. That is how code outside this package is used; no
  registration step is needed. Registration through Python entry points can be
  added when an external package needs short names (M4.1).
- A class is imported only when it is created. Heavy dependencies therefore
  load only for the components in use, and a missing extra produces an error
  that names the extra to install.
- Creation is validated: unknown names list the available ones, and a component
  whose `tasks` do not include the task of the spec is rejected.

Components are created at the moment their inputs exist:

| Component | Created by | When | From |
| --- | --- | --- | --- |
| Orchestrator, sinks | Campaign command | Once per campaign | Spec |
| Provisioner | Whatever runs the case: an executor or a platform function | Once per process | Case |
| Loader, evaluators | `run_case` | Before deployment | Case |
| Adapter, transport or invoker | `run_case` | Inside the deployment context | Case and `Deployment` |
| Metrics managers | `run_case` | Inside the deployment context | Provisioner default, spec and `Deployment` |

Initialization then has one path, whatever the entry point:

```text
spec file  ->  BenchmarkSpec  ->  resolved cases  ->  CampaignPlan
orchestrator, for each case of the plan:
    run_case(case, provisioner)
        loader, evaluators            created from the case
        deployment                    from the provisioner
        invoker, metrics managers     created from the case and the deployment
        BenchmarkManager.run()   ->   RunResult
    ->  CaseResult  ->  sinks
collect  ->  result store  ->  reports
```

## 10. DigitalHub integration

### 10.1 Concept mapping

| Framework concept | DigitalHub entity |
| --- | --- |
| Model source | Model entity, referenced as `store://<project>/model/...` |
| Dataset | Artifact or dataitem, referenced as `store://...` |
| Target profile | `spec.profile` of a run |
| Preparation (TVM) | `tvm+build` and `tvm+compile` runs; the compiled model is a Model entity |
| Deployment | A serve run (`<kind>+serve:run`); the endpoint is `status.service.url` |
| Campaign and case labels | `metadata.labels` of the serve run |
| Runtime metrics | Core resource metrics of the serve run, and the platform Prometheus for anything else |
| Case executed in the platform | A `python+job` run; a `hydra+subtask` run under the Hydra orchestrator |
| Campaign executed in the platform | One of three: job runs submitted by the built-in scheduler, `hydra+job` sweeps, or a `hera+pipeline` run |
| Result | Run metrics, an artifact, and metrics on the Model entity; the results table of a campaign as a dataitem |

### 10.2 Execution modes

The same case runner serves three modes. Only the orchestrator, the access path
and the result sink change.

| | A. External driver | B. Platform job | C. Platform campaign |
| --- | --- | --- | --- |
| Orchestrator | `local` | Not used: one case | `digitalhub-jobs`, `digitalhub-hydra` or `digitalhub-hera` |
| Case runs | In a local subprocess | In a `python+job` run | In one platform run per case |
| Model service | Serve run in the platform | Serve run in the platform | Serve run in the platform |
| Endpoint access | Port-forward, host rewrite or direct | In-cluster service address | In-cluster service address |
| Result sink | Campaign directory | Run metrics and artifact | Run metrics and artifacts, collected into the campaign directory |
| Roadmap | M3, M4 | M5 | M6 |

Mode A is the current way of working. Modes B and C move the driver next to the
service, which removes the network between the user's machine and the cluster
from the latency figure.

### 10.3 DigitalHub provisioners

`digitalhub` takes an existing serve run and a list of profiles, as in the
original design input. For each case it starts a copy of the run with the
target profile and the campaign and case labels, waits for its service, probes
readiness and yields a `Deployment` whose handle holds the project and run
identifier. On exit it stops the run. Its `sweep` lists the serve runs of the
project that carry the labels of a campaign and stops those still running.

`digitalhub-tvm` adds preparation: build once, compile once per architecture,
then serve the compiled model on each target. Before building, it looks for a
Model entity with the name derived from the source model, the architecture and
the build settings, and reuses it.

Endpoint access is a strategy of the provisioner, chosen in the spec:

| Access | Use |
| --- | --- |
| `direct` | The service URL is reachable as published. |
| `port-forward` | The driver is outside the cluster; a `dhcli port-forward` process is managed for the case. |
| `host-rewrite` | The service is reachable under another domain, such as a testbed DNS zone. That domain replaces the cluster domain in the service hostname. It is configuration, not code. |
| `in-cluster` | The driver runs in the platform and uses the service address directly. |

### 10.4 Credentials and runtime metrics

One credential source serves deployment and metrics: the DigitalHub SDK
configuration. Outside the platform this is the environment set up with the
command-line tool; inside a run it is what the platform injects (M3.6, M5.6).

The `dhcore` metrics manager is created from a `Deployment`, so it always asks
for the right project and run. It refreshes the token once on an authorization
error, because collection happens at the end of a long run.

The `prometheus` metrics manager reads from the Prometheus that serves the
platform. Outside the cluster it needs a reachable URL and a token; inside a
run it uses the in-cluster address and a project secret. Project users may
query it both ways. Power readings come from the external meters. Which
exporters publish GPU figures for the edge devices must be checked on the
cluster.

### 10.5 Benchmark job (mode B)

The case runner is packaged as a `python+job` function. The handler is thin:

```python
def benchmark_case(project, run, case: dict):
    case = BenchmarkCase.from_dict(case)          # a resolved case
    provisioner = create(
        "provisioner", case.runtime.provisioner,
        project=project.name, access="in-cluster", **case.runtime.options,
    )
    result = run_case(case, provisioner)
    DigitalHubSink(project, run).write(result)
    return {"status": result.status}
```

The job receives a resolved case, so it computes nothing about the campaign
and the result carries the same identifier wherever the case runs.

Two more handlers complete what an orchestrator may need to run in the
platform. `benchmark_prepare` calls `Provisioner.prepare` for one model and
target. `benchmark_report` runs the reducers over the results of a campaign
(M5.3, M6.4).

`DigitalHubSink` writes the result three ways (M5.4):

- scalar metrics on the run, with `run.log_metric`;
- the full result document as an artifact, with `project.log_artifact`;
- the summary on the Model entity, with `model.log_metrics`, keyed by profile.

The dataset is passed as a `store://` input, so the run records which version
it used (M5.2).

**Driver placement.** The job must not run on the device it measures, or it
competes with the service for CPU and memory. The spec names a
`driver_profile`. A spec whose driver profile equals a target profile is
rejected, unless it sets `allow_colocated_driver`. The result records the node
the driver ran on (M5.5).

### 10.6 Campaign in the platform (mode C)

Mode C runs a plan with one of three orchestrators. All three run the same
benchmark function on the same resolved cases, so they give the same results.
They differ in who schedules, in what the platform console shows, and in what a
team already operates.

| | `digitalhub-jobs` | `digitalhub-hydra` | `digitalhub-hera` |
| --- | --- | --- | --- |
| Scheduled by | The built-in scheduler | Hydra multirun with the DigitalHub launcher | Argo Workflows |
| Platform runs | One `python+job` run per case; optionally one for the scheduler | One `hydra+job` run per device, one `hydra+subtask` run per case | One `hera+pipeline` run with one step per case |
| A process must stay alive | Yes: the scheduler, on a laptop or as a job | Only to submit, wait and collect | No |
| Devices kept exclusive by | A lock in the scheduler | One serial sweep per device | Chained steps |
| Preparation | Called by the scheduler | Run before the sweeps are submitted | Steps of the graph |
| Fits a team that | Wants no extra runtime | Already sweeps configurations with Hydra | Wants the campaign as a graph in the console |

`digitalhub-jobs` is built first (M6.2). The other two follow when a team
needs them, and their mappings below are to be confirmed by the spike of M6.1.

#### Built-in scheduler with platform jobs

`digitalhub-jobs` is the scheduler of section 7.3 with the `digitalhub-job`
executor. For each case the executor submits one run of the benchmark function
with the resolved case, waits for it, and reads the result artifact back.

The scheduler itself is a light process. It can run on a laptop, or be
submitted as a `python+job` run of a campaign function, which makes the whole
campaign one platform run with no machine outside the cluster involved (M6.2).

#### Hydra runtime

The DigitalHub Hydra runtime runs a Python function decorated with
`hydra.main`. A `hydra+job` run starts it in multirun mode, and the DigitalHub
launcher runs each combination of the sweep as a `hydra+subtask` run, up to
`workers` at a time.

- **Function.** The benchmark function is registered a second time, as a
  `hydra` function. Its body is the same call to `run_case`.
- **Sweep.** The orchestrator writes the resolved cases of the plan into the
  Hydra configuration and sweeps over the case identifier. Hydra launches the
  cases; it does not expand the matrix, so identifiers stay those of
  section 7.2.
- **Exclusivity.** The launcher has one parallel limit and no lock. The
  orchestrator therefore submits one `hydra+job` run per device key with
  `workers: 1`. The cases of a device run in sequence, and the sweeps of
  different devices run side by side, up to `max_parallel`.
- **Driver.** Each subtask is a separate platform run. The launcher sets its
  profile and resources, so the driver profile of the plan goes there.
- **Preparation.** A sweep has no dependencies between its jobs. The
  orchestrator runs the preparations first, as job runs of `benchmark_prepare`,
  and submits the sweeps when they have ended.

This mapping is read from the published packages, `digitalhub-runtime-hydra`
0.16.1 and `hydra-dh-launcher` 0.16.6. The platform knowledge base for version
0.16 does not describe the runtime. One point needs the spike: what happens to
a sweep when one subtask fails (M6.7).

#### Hera workflow

The orchestrator generates a Hera pipeline from the plan, registers it as a
`hera` workflow and runs it. Each step calls a platform function through the
`step` function of `digitalhub_runtime_hera.dsl`.

- **Preparation.** One step per preparation, running `benchmark_prepare`.
- **Cases.** One step per case, running `benchmark_case` with the resolved
  case. It depends on its preparation.
- **Exclusivity.** The cases of one device key are chained, so they never
  overlap. Chains of different devices run in parallel, up to `max_parallel`.
- **Failures.** A case step succeeds even when the case failed, because the
  failure is in the result. The chain continues.
- **Report.** A last step runs `benchmark_report`.
- **Resume.** A new workflow is generated from the cases that remain.

```mermaid
flowchart LR
    BU["prepare<br/>arm64"] --> J1["case 1<br/>jetson-orin"]
    BU2["prepare<br/>arm64_pi5"] --> J3["case 3<br/>raspberrypi5"]
    J1 --> J2["case 2<br/>jetson-orin"]
    J3 --> J4["case 4<br/>raspberrypi5"]
    J2 --> AG["report<br/>model.json"]
    J4 --> AG
```

#### Common to the three

Each benchmark job starts and stops its own serve run through the provisioner,
whatever the orchestrator. Serving is never a step of its own. Teardown
therefore stays inside one context manager, and the labels let the campaign
command sweep what a failed job leaves.

The campaign ends with the reducers of section 7.5, which log the results
table as a dataitem and `model.json` as an artifact (M6.4, M6.5). The scheduler and the
Hera workflow run `benchmark_report` as their last step. With Hydra, the
process that submitted the sweeps runs it after they end.

## 11. Extending the framework

| To add | Write | Register as |
| --- | --- | --- |
| A dataset for an existing task | A `DataLoader` that yields the task's samples | `data_loader` |
| A model for an existing task | Usually nothing: configure an existing adapter. Otherwise a `ModelAdapter` | `model_adapter` |
| A quality metric | An `Evaluator` with `update` and `compute` | `evaluator` |
| A serving protocol | A `Transport` | `transport` |
| A task | A `Task` definition, then at least one loader, adapter and evaluator | `task` |
| A hardware profile | No code: a target in the spec and a node in `cluster.json` | — |
| A runtime metric | No code: a named query under `metrics.collect` in the spec | — |
| A metrics source | A `MetricsManager` | `metrics_manager` |
| A platform | A `Provisioner` and, if it exposes runtime metrics, a `MetricsManager` | `provisioner`, `metrics_manager` |
| A scheduling mechanism | An `Orchestrator` that honours the contract of section 7.3 | `orchestrator` |
| A result destination | A sink with `write(result)` | `sink` |

A component outside this package needs no registration: the spec names it by
import path (section 9).

## 12. Package layout

```text
task_benchmark/
    benchmark_manager.py      # BenchmarkManager
    cli.py                    # task-benchmark run | collect | report | cleanup
    core/                     # contracts and orchestration, no heavy dependencies
        task.py  data_loader.py  invoker.py  evaluator.py  metrics_manager.py
        load.py  result.py  labels.py
        deployment.py  provisioner.py  runner.py
        registry.py  spec.py  matrix.py  plan.py  orchestrator.py
        scheduler.py  executor.py  store.py  report.py  cluster.py
    impl/                     # implementations, heavy dependencies behind extras
        tasks/                # one module per task of section 15
        data_loader/
        invoker/              # model adapters and transports
        evaluator/
        metrics_manager/      # dhcore, prometheus, local_process, mockup
        provisioner/          # local, static, digitalhub, digitalhub_tvm
        orchestrator/         # local, digitalhub_jobs, digitalhub_hydra, digitalhub_hera
        sink/                 # digitalhub
```

`core/store.py` is the campaign store and the file sink. `core/scheduler.py`
and `core/executor.py` hold the built-in scheduler, which the `local` and
`digitalhub-jobs` orchestrators share.

`core` depends on the standard library, NumPy and PyYAML. Everything else is an
extra: `hf`, `grpc`, `audio`, `digitalhub`, `hydra`, `hera`, and
`task-inference` for the task-level adapters (M5.1).

## 13. From the current code to this design

| Today | In this design | Roadmap |
| --- | --- | --- |
| Task names `image-classification` and `text-transcription`, as folder names | Task objects named as in `task-inference`; `text-transcription` becomes an alias of `automatic-speech-recognition` | M2.5 |
| `DataLoader.next()` returns `(id, data)`; `labels_for`, `transcript_for` | `Sample` with reference; re-iterable, seeded loader | M1.1, M2.2 |
| `Invoker.invoke(data)` returns raw output; `label_for` on the invoker | `Invoker` returning `Invocation`; `ModelAdapter` plus `Transport`; label spaces | M2.4 |
| `BatchedImageInvoker` in the TVM example | `imagenet-224` model adapter | M2.4 |
| `OpenInferenceInvoker` and a separate transcription HTTP client | One Open Inference transport for all tasks | M1.3, M1.4, M2.4 |
| `Evaluator.evaluate()` returns one value in 0 to 1 | Accumulating evaluator: `update` and `compute` with named metrics | M2.3 |
| `MetricsManager.collect_metrics(service_id, ...)`, called by the example, CPU and memory only | A manager created for a deployment; `start`, `collect(window, metrics)`, `stop`, called by the benchmark manager; any named metric | M1.5, M2.6, M2.10, M3.6 |
| `examples/json/prometheus_metrics.json`, used by nothing | Test fixture of the `prometheus` metrics manager | M3.9 |
| `BenchmarkManager.run_benchmark()` returns series | Seven phases returning `RunResult` | M1.2, M1.7, M2.6, M2.7, M2.11 |
| `DHCoreDeployManager.deploy()` returns URLs | `digitalhub` provisioner yielding `Deployment` | M3.1, M3.4 |
| `DHCoreDeployManager.deployTVM()` | `digitalhub-tvm` provisioner with `prepare` that reuses compiled models | M3.5 |
| `extract_run_id`, `open_inference_service` | `Deployment.handle`, endpoint access strategies | M3.1, M3.4 |
| `benchmark_service`, `benchmark_deployments` in the example | `run_case`, a plan and an orchestrator | M3.7, M4.4 |
| `examples/tvm/*.yml` plus environment variables | `BenchmarkSpec` | M4.2 |
| `json/metrics_schema.json` | `json/result_schema.json`, version 2 | M1.10, M2.7 |
| `json/model_schema.json`, produced by nothing | Output of the reducers, with three schema changes | M4.6 |
| `json/cluster_schema.json`, read by nothing | Spec validation against the cluster, through a name map | M4.8 |

## 14. Design decisions

- **Ground truth travels with the sample.** Evaluators need no loader, and
  loaders hold no per-sample state.
- **Evaluators accumulate.** Detection, segmentation and word error rate are
  computed over the whole run from boxes, masks and counts. A contract
  that passes per-sample numbers cannot carry them.
- **Scoring happens after measuring.** An evaluator's cost must not appear in a
  throughput figure.
- **Only the first pass over the dataset is scored.** Repeating a dataset
  lengthens the measurement; it must not count samples twice.
- **Adapter and transport are separate.** A new model normally means new
  configuration, and a new protocol is written once for all tasks.
- **Request latency excludes client-side processing.** Otherwise a slower
  driver machine would make a device look slower.
- **Device speed is measured against the wall clock.** Request times add up to
  more than the elapsed time under concurrency.
- **One sample per request.** Batching changes latency, throughput and memory
  together, and needs a batch interface on the invoker and the adapter. It is
  left out of the first version. Batching done by the server under concurrent
  load is still measured, because the client does not see it.
- **Classes are compared by index within a named label space.** Label text
  differs between datasets and model cards for the same class.
- **Variants are tasks.** A task with one reference type and one primary
  metric keeps every check simple.
- **Runtime metrics are requested by name, not built in.** CPU and memory are
  not enough for edge hardware, where GPU load, power and temperature decide a
  deployment. A Prometheus source makes a new metric a matter of configuration.
- **A metrics manager is connected when created.** The run layer then needs no
  knowledge of deployments.
- **Teardown belongs to a context manager, and labels cover what it cannot.**
  A guarantee that depends on every caller writing `try/finally` is not a
  guarantee, and no code runs in a killed process.
- **One case per device at a time.** Co-located services share CPU, memory and
  thermal budget on edge hardware.
- **The driver stays off the measured device.** The benchmark client is itself
  a workload.
- **Failures are recorded, not raised, above the run layer.** A campaign of
  hours should lose one case, not everything.
- **Components are created by name.** The same spec must build the same
  benchmark on a laptop and inside a platform job.
- **Datasets must allow use and redistribution.** A dataset stored in the
  platform is passed on to every user of the project.
- **Scheduling is replaceable; planning and reporting are not.** Teams
  schedule with the built-in scheduler, Hydra or Hera. Case identity, the case
  runner, resume and reports are written once, so a result does not depend on
  the choice.
- **One contract for every orchestrator.** The rules are few and testable, and
  the same test suite runs against each implementation.
- **Device exclusivity is checked as well as planned.** Orchestrators enforce
  it in different ways, so the case runner marks a result measured on a shared
  device.
- **A case identifier covers the resolved case.** Resume is safe only if every
  setting that changes a result changes the identifier.
- **Serving runtime and load are dimensions of the matrix.** Choosing how to
  serve a model, and knowing its capacity under a latency budget, both need
  cases that differ only in those.
- **Each load setting is a case of its own.** It is deployed again. That costs
  a deployment per setting, and keeps identity, resume and results uniform.
- **One table holds all results.** Filtering and comparing need rows and
  columns, not a document per case.

Points still open are listed under "Open questions and risks" in
[roadmap.md](roadmap.md).

## 15. Task catalogue

The catalogue defines eleven tasks: nine on images and two on audio. They take
their names, inputs and outputs from
[task-inference](https://github.com/scc-digitalhub/task-inference) (version
0.1.1b1, commit `9c9267b`). Video tasks are deferred (section 15.6).

### 15.1 Overview

| Task | Domain | Status | Primary metric | Work unit | Candidate datasets |
| --- | --- | --- | --- | --- | --- |
| `image-classification` | image | implemented | `top1_accuracy` | image | ImageNet-1k validation, ImageNette |
| `zero-shot-image-classification` | image | specified | `top1_accuracy` | image | ImageNette, CIFAR-10 |
| `object-detection` | image | specified | `map` | image | COCO val2017 |
| `zero-shot-object-detection` | image | specified | `map` | image | COCO val2017 |
| `image-segmentation` | image | specified | by variant: `miou`, `mask_map` or `pq` | image | ADE20K, COCO val2017, Cityscapes |
| `mask-generation` | image | specified | `ar_1000` | image | COCO val2017 masks |
| `depth-estimation` | image | specified | `abs_rel` | image | NYU Depth v2, KITTI |
| `visual-question-answering` | image | specified | `vqa_accuracy` | image | VQAv2 validation |
| `image-anonymization` | image | specified | `region_recall` | image | WIDER FACE, COCO val2017 (person) |
| `automatic-speech-recognition` | audio | implemented as `text-transcription` | `wer` | audio second | LibriSpeech, Common Voice |
| `audio-classification` | audio | specified | `top1_accuracy`; `map` for the `multilabel` variant | audio second | Speech Commands, ESC-50, AudioSet |

Status values: *implemented* means a loader, an invoker and an evaluator exist
in this repository; *specified* means the task is defined in `task-inference`
but not yet here. Milestone M7 of the roadmap schedules the tasks that are not
yet implemented. Object detection, image anonymization and image segmentation
come first, in that order.

Datasets are candidates. Only datasets whose licence allows use and
redistribution are used and stored in the platform. Each candidate is checked
against that rule before its loader is written, and replaced if it fails
(M7.13).

`image-segmentation` and `audio-classification` have variants, which are
registered as tasks of their own (section 5.1).

### 15.2 Conventions for every task

- **Technical metrics are the same for all tasks.** Latency, throughput, work
  rate and error rate come from the manager (section 5.6); CPU, memory and
  any other runtime metric come from the metrics manager (section 5.5). The
  sections below list only what is specific to a task.
- **Quality metrics come from evaluators.** Each metric has a name, a unit and
  a direction: ↑ means higher is better, ↓ means lower is better.
- **Task parameters are part of the case.** Values such as `top_k`,
  `threshold`, candidate labels or language change both quality and speed. They
  are set under `parameters` in the spec, with defaults from the task. They are
  included in the case identifier, sent with every request, passed to the
  evaluators and written to the result.
- **One sample per request.** The `task-inference` inputs are lists. A case
  sends a list of one. Batching is not in the first version (section 14).
- **Metrics are computed over the whole run.** Mean average precision,
  panoptic quality or word error rate are not averages of per-sample values.
  The evaluator takes in each prediction with `update` and computes the metric
  in `compute` (section 5.4).
- **Each sample is scored once.** When the dataset is repeated to fill a
  duration, only the first pass is scored (section 5.6).
- **References use the dataset's native annotation.** The loader converts it to
  the reference type of the task; the adapter converts the model output to the
  prediction type. Evaluators see only those two types.

### 15.3 Image tasks

#### `image-classification`

Assign one class to an image.

- **Input:** one image.
- **Reference:** one or more class indices in a label space.
- **Prediction:** up to `top_k` scored labels, best first. Each is resolved to
  an index in the label space, or marked unresolved (section 5.3).
- **Parameters:** `top_k`.

| Metric | Meaning | Direction |
| --- | --- | --- |
| `top1_accuracy` (primary) | Share of images whose best label is a reference class | ↑ |
| `top5_accuracy` | Share of images with a reference class among the five best labels | ↑ |
| `macro_f1` | Mean of per-class F1; not inflated by frequent classes | ↑ |
| `unmapped_label_rate` | Share of predictions whose label is not in the label space | ↓ |

#### `zero-shot-image-classification`

Assign one of a list of candidate labels, given at request time, to an image.

- **Input:** one image and the candidate labels.
- **Reference:** the index of the correct candidate.
- **Prediction:** all candidates with scores, best first.
- **Parameters:** the candidate labels and the prompt template that turns a
  class name into a candidate, for example "a photo of a {label}".

| Metric | Meaning | Direction |
| --- | --- | --- |
| `top1_accuracy` (primary) | Share of images whose best candidate is correct | ↑ |
| `top5_accuracy` | Share of images with the correct candidate among the five best | ↑ |
| `macro_f1` | Mean of per-class F1 | ↑ |

The number of candidates drives latency, so it is recorded with the result.
Results are comparable only between cases with the same candidates and
template.

#### `object-detection`

Locate objects of known classes in an image.

- **Input:** one image.
- **Reference:** boxes with class indices, and the dataset's flags for crowd or
  ignored regions.
- **Prediction:** boxes in pixel coordinates (`xmin`, `ymin`, `xmax`, `ymax`),
  each with a label and a score.
- **Parameters:** `threshold`, the minimum score of a returned detection.

| Metric | Meaning | Direction |
| --- | --- | --- |
| `map` (primary) | Mean average precision over classes, averaged over IoU thresholds 0.50 to 0.95 | ↑ |
| `map_50` | Mean average precision at IoU 0.50 | ↑ |
| `map_75` | Mean average precision at IoU 0.75 | ↑ |
| `map_small`, `map_medium`, `map_large` | `map` by object size | ↑ |
| `ar_100` | Average recall with at most 100 detections per image | ↑ |

Average precision integrates over scores, so the case must use a low
`threshold`. A high threshold removes low-score detections and lowers `map`.
A second case with the production threshold measures the speed users will see.

#### `zero-shot-object-detection`

Locate objects described by candidate labels given at request time.

- **Input:** one image and the candidate labels.
- **Reference:** boxes with the index of the matching candidate.
- **Prediction:** boxes with a candidate label and a score.
- **Parameters:** the candidate labels and `threshold`.

| Metric | Meaning | Direction |
| --- | --- | --- |
| `map` (primary) | As for `object-detection`, over the candidate labels | ↑ |
| `map_50` | Mean average precision at IoU 0.50 | ↑ |
| `ar_100` | Average recall with at most 100 detections per image | ↑ |

#### `image-segmentation`

Label the pixels of an image. The service has one contract with a `subtask`
parameter. The framework registers three tasks for it, one per variant, each
with its own reference and metrics. The task name sets `subtask` in the
request.

- **Input:** one image.
- **Prediction:** segments, each a binary mask with a label and a score.
- **Parameters:** `threshold`, `mask_threshold`,
  `overlap_mask_area_threshold`.

| Registered task | Reference | Metrics | Direction |
| --- | --- | --- | --- |
| `image-segmentation/semantic` | One class per pixel | `miou` (primary): mean over classes of intersection over union; `pixel_accuracy` | ↑ |
| `image-segmentation/instance` | One mask and class per object | `mask_map` (primary): mean average precision on masks, IoU 0.50 to 0.95; `mask_map_50` | ↑ |
| `image-segmentation/panoptic` | One class per pixel and one identity per object | `pq` (primary): panoptic quality; `sq` segmentation quality; `rq` recognition quality | ↑ |

Masks are large. The response size is recorded, because on edge devices
encoding and sending masks can cost more than inference. The adapter hands
masks to the evaluators run-length encoded, so a pass of predictions fits in
memory.

#### `mask-generation`

Produce masks for everything in an image, without classes.

- **Input:** one image.
- **Reference:** the object masks of the dataset, classes ignored.
- **Prediction:** masks, each with a quality score.
- **Parameters:** `pred_iou_thresh`, `stability_score_thresh` and the crop
  settings, which control how many masks are produced.

| Metric | Meaning | Direction |
| --- | --- | --- |
| `ar_1000` (primary) | Average recall of reference masks with at most 1000 predicted masks, IoU 0.50 to 0.95 | ↑ |
| `ar_100` | The same with at most 100 predicted masks | ↑ |
| `mean_best_iou` | For each reference mask, the IoU of its best predicted mask, averaged | ↑ |
| `masks_per_image` | Mean number of predicted masks; context for time and response size | — |

#### `depth-estimation`

Predict the distance of each pixel from the camera.

- **Input:** one image.
- **Reference:** a depth map in metres and a mask of valid pixels.
- **Prediction:** a depth map of the image's height and width.
- **Parameters:** `alignment`, either `metric` or `scale-shift`. It is used by
  the evaluator only and is not sent to the service.

| Metric | Meaning | Direction |
| --- | --- | --- |
| `abs_rel` (primary) | Mean of absolute error divided by true depth | ↓ |
| `rmse` | Root mean squared error, in metres | ↓ |
| `delta_1` | Share of pixels predicted within a factor of 1.25 of the true depth | ↑ |
| `silog` | Scale-invariant logarithmic error | ↓ |

Some models predict relative depth. With `alignment: scale-shift` the
prediction is fitted to the reference by least squares before scoring. Results
with different alignment are not comparable, and `rmse` in metres is meaningful
only with `metric`. A depth map is scored as it arrives when memory is short:
the case then sets `scoring: inline`.

#### `visual-question-answering`

Answer a question about an image.

- **Input:** one image and a question.
- **Reference:** the accepted answers; VQAv2 gives ten human answers.
- **Prediction:** up to `top_k` answers with scores, best first.
- **Parameters:** `top_k`.

| Metric | Meaning | Direction |
| --- | --- | --- |
| `vqa_accuracy` (primary) | Per question, the number of human annotators who gave the model's best answer, divided by 3 and capped at 1; averaged | ↑ |
| `exact_match` | Share of questions whose best answer equals the most common reference answer | ↑ |
| `topk_accuracy` | Share of questions with an accepted answer among the returned ones | ↑ |

Answers are normalised before comparison: case, punctuation, articles and
number words. The normalisation policy is part of the evaluator configuration.

#### `image-anonymization`

Hide sensitive regions, such as faces or persons, in an image.

- **Input:** one image.
- **Reference:** boxes or masks of the regions that must be hidden.
- **Prediction:** the anonymised image and the number of regions hidden. The
  task as defined in `task-inference` returns no boxes.
- **Parameters:** `strategy` (`blur`, `pixelate` or `black_box`), `classes`,
  `threshold`, `blur_radius`.

Because the output is an image, the evaluator compares it with the input. A
pixel is *altered* when it differs from the input by more than a tolerance.

| Metric | Meaning | Direction |
| --- | --- | --- |
| `region_recall` (primary) | Share of reference regions with at least half their area altered | ↑ |
| `region_coverage` | Mean share of each reference region's area that is altered | ↑ |
| `over_anonymization` | Share of pixels outside all reference regions that are altered | ↓ |
| `region_count_error` | Mean absolute difference between the reported and the true number of regions | ↓ |
| `residual_detection_rate` (optional) | Share of reference regions that a fixed reference detector still finds in the output | ↓ |

`region_recall` is the privacy figure: a missed region is a leak.
`residual_detection_rate` tests whether the chosen strategy really hides the
content; it needs a second model and is therefore a separate, optional
evaluator.

Comparing pixels has a known weakness. Blurring a region of uniform colour
changes no pixel, so that region counts as not hidden although the service
handled it. Two things limit the effect: quality cases use the `black_box`
strategy, which alters every pixel of a region, and the tolerance is recorded.
The task will not be extended to return the regions it hid, so pixel comparison
stays the method.

### 15.4 Audio tasks

#### `automatic-speech-recognition`

Transcribe speech to text. The current code implements it as
`text-transcription`.

- **Input:** a mono waveform and its sampling rate.
- **Reference:** the transcript.
- **Prediction:** the transcript, and timestamped chunks when requested.
- **Parameters:** `language`, `return_timestamps`.

| Metric | Meaning | Direction |
| --- | --- | --- |
| `wer` (primary) | Word error rate over the whole run: substitutions, deletions and insertions divided by reference words | ↓ |
| `cer` | The same on characters; needed for languages without clear word boundaries | ↓ |
| `mean_sample_wer` | Mean of per-clip word error rate; weights short clips as much as long ones | ↓ |
| `rtf` | Real-time factor: request time divided by audio duration, over the run | ↓ |

Text is normalised before comparison: case, punctuation and whitespace. The
policy is part of the evaluator configuration and is recorded, because `wer`
depends on it. `rtf` is the `time_per_unit` of section 5.6. A value above 1
means one stream of live audio cannot be followed. How many streams a device
carries is read from `work_rate` under concurrent load. Timestamp accuracy is
not evaluated.

#### `audio-classification`

Assign classes to an audio clip: keyword spotting, sound events, language or
speaker identification. Two tasks are registered: `audio-classification` for
single-label datasets and `audio-classification/multilabel` for datasets where
a clip has several classes.

- **Input:** a mono waveform and its sampling rate.
- **Reference:** one class index; a set of indices in the `multilabel`
  variant.
- **Prediction:** up to `top_k` scored labels, best first.
- **Parameters:** `top_k`.

| Metric | Variant | Meaning | Direction |
| --- | --- | --- | --- |
| `top1_accuracy` (primary) | single-label | Share of clips whose best label is the reference class | ↑ |
| `macro_f1` | single-label | Mean of per-class F1 | ↑ |
| `map` (primary) | `multilabel` | Mean over classes of average precision | ↑ |
| `rtf` | both | Real-time factor | ↓ |

Multi-label evaluation needs a score for every class, so the `multilabel` task
sets the default of `top_k` to the number of classes.

### 15.5 Evaluators

"Keeps" is the state an evaluator holds between `update` calls.

| Evaluator | Tasks | Metrics | Keeps | Candidate library |
| --- | --- | --- | --- | --- |
| `top-k` | `image-classification`, `zero-shot-image-classification`, `audio-classification` | `top1_accuracy`, `top5_accuracy`, `unmapped_label_rate` | counters | none |
| `classification-f1` | the same three | `macro_f1` | confusion matrix | none |
| `multilabel-map` | `audio-classification/multilabel` | `map` | scores per class and clip | none |
| `coco-detection` | `object-detection`, `zero-shot-object-detection` | `map`, `map_50`, `map_75`, by size, `ar_100` | boxes | `pycocotools` |
| `semantic-segmentation` | `image-segmentation/semantic` | `miou`, `pixel_accuracy` | confusion matrix | none |
| `coco-instance-segmentation` | `image-segmentation/instance` | `mask_map`, `mask_map_50` | encoded masks | `pycocotools` |
| `panoptic-quality` | `image-segmentation/panoptic` | `pq`, `sq`, `rq` | per-class match counts and IoU sums | `panopticapi` |
| `mask-recall` | `mask-generation` | `ar_100`, `ar_1000`, `mean_best_iou`, `masks_per_image` | best IoU per reference mask | `pycocotools` |
| `depth` | `depth-estimation` | `abs_rel`, `rmse`, `delta_1`, `silog` | error sums and pixel counts | none |
| `vqa` | `visual-question-answering` | `vqa_accuracy`, `exact_match`, `topk_accuracy` | counters | none |
| `anonymization` | `image-anonymization` | `region_recall`, `region_coverage`, `over_anonymization`, `region_count_error` | counters and area sums | none |
| `residual-detection` | `image-anonymization` | `residual_detection_rate` | counters | a reference detector |
| `wer` | `automatic-speech-recognition` | `wer`, `cer`, `mean_sample_wer` | error and length totals | `jiwer` |

`rtf` is a speed figure. The manager derives it from work units and request
times (section 5.6); no evaluator is involved.

### 15.6 Tasks deferred or not yet specified

- **Video tasks are deferred.** `video-classification` and `object-tracking`
  were drafted and taken out on 2026-12-08, to be taken up again later.
  `task-inference` defines neither. They would add frames as a work unit, with
  frames per second measured against the source frame rate. Tracking would
  also need a sample that holds a whole sequence, an invoker that keeps a
  session, and a load pattern that sends frames at the source rate. Its usual
  metrics are HOTA, MOTA and IDF1.

- `image-text-to-text` is named in the `task-inference` README, but the library
  has no definition for it at the referenced commit.
- Speaker diarization, with diarization error rate, and sound event detection,
  with event-based F1, are natural next audio tasks. Neither is defined in
  `task-inference`.
