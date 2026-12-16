# Metrics Managers

## `dhcore` (framework)

`task_benchmark/impl/metrics_manager/dhcore.py` implements the framework
contract (`supports`, `accepts`, `start`, `collect(window, requests)`, `stop`;
see `docs/framework-design.md`) on top of Core's resource metrics. It is the
default manager of the `digitalhub-tvm` provisioner, created from each
`Deployment` (`handle.project`, `handle.run_id`):

```yaml
metrics:
  collect: [cpu, memory, network_rx, network_tx]
  # - {name: cpu_requested, query: cpu-requested, unit: cores, manager: dhcore}

runtimes:
  tvm:
    provisioner: digitalhub-tvm
    metrics_options: {wait_timeout_s: 120, poll_interval_s: 10}
```

| Name | Core series | Unit | Notes |
| --- | --- | --- | --- |
| `cpu` | `cpu` | cores | summed over the containers of the run |
| `memory` | `memory` | bytes | summed over the containers |
| `network_rx` | `*-receive` | bytes/s | summed over interfaces; Core labels it `bytes`, but the values are already a rate |
| `network_tx` | `*-send` | bytes/s | as above |

**Where Core's series come from.** Core reads them from Prometheus itself
(`providers/prometheus-metrics-provider` in `scc-digitalhub/digitalhub-core`).
It runs one range query per series at a 15 s step, from the creation of the run
to 5 minutes after its last update, and drops series without a `container`
label (the pod-level aggregate). The queries of its default configuration:

| Core series | PromQL |
| --- | --- |
| `cpu` | `rate(<cpu counter>{<run filter>}[2m])`, per pod and container |
| `memory` | `<working set>{<run filter>}`, per pod and container |
| `<interface>-receive`, `<interface>-send` | `rate(container_network_{receive,transmit}_bytes_total{<run filter>}[2m])`, per pod |

The run filter is `{<label>=~".*<run id>.*"}`. On the platform the series are
`dhcore_container_cpu_usage_seconds_total` and
`dhcore_container_memory_working_set_bytes`: the second name is in the
`__name__` label of the memory entries, the first in
`examples/json/prometheus_metrics.json`.

Each point of `cpu` and of the network series is therefore an average over
the **two minutes** before it. In a short window, the first points also
reflect the time before the run. Use the `prometheus` manager, which
differentiates the raw counter inside the window, when this matters.

Any other Core series is reachable as a custom request addressed to the manager
(`manager: dhcore`, `query` = the Core series name, `kind: counter` for rates);
it keeps the labels of its entry (pod, container, node) and is not summed.

- **Endpoint and credentials** come from the DigitalHub SDK
  (`get_credentials_and_config()`: `DHCORE_ENDPOINT`, a bearer token or basic
  user and password). The SDK has no call for resource metrics, so the manager
  sends `GET {endpoint}/api/v1/-/{project}/resource_metrics/runs/{run_id}`
  itself. On a `401` it calls `refresh_token()` once and retries.
- **Clock offset**: read from the `Date` header of Core's answer. Under 1 s it
  is ignored; otherwise the window is moved to Core's clock and the points back
  to the driver's, and `clock_offset_s` is reported on each series.
- **Late points**: Core samples every 15 s and publishes with a delay. The
  manager polls (`poll_interval_s`) until a point at or after the end of the
  window exists, at most `wait_timeout_s`; otherwise the series says so in
  `reason`. An empty window gets a reason that states the step, and fewer than
  three points get the usual warning: plan runs of at least ~45 s.
- Only entries whose `dhcore_run` label is the run are used. A run with no
  resource metrics fails each requested metric on its own, never the case.

## `prometheus` (framework)

`task_benchmark/impl/metrics_manager/prometheus.py` reads any series a
Prometheus server holds, selected by PromQL templates (roadmap M3.9). It is
declared in `metrics.managers` and created per case with the deployment:

```yaml
metrics:
  managers:
    - name: prometheus
      url: https://<prometheus host>          # or the PROMETHEUS_URL variable
      credentials: {secret: PROMETHEUS_TOKEN}
      step: 15s
      # series: dhcore                        # see "Built-in queries"
      # queries: {power: 'meter_watts{device="$node"}'}
  collect:
    - cpu                                     # built-in queries
    - memory
    - network_rx
    - network_tx
    - name: cpu_throttled                     # custom: query and unit
      query: 'sum(container_cpu_cfs_throttled_seconds_total{pod=~"$pod"})'
      unit: s/s
      kind: counter
```

**Routing.** The managers of `metrics.managers` come before the default of the
provisioner. With `digitalhub-tvm`, the order is first `prometheus`, then
`dhcore`. Prometheus has built-in queries for `cpu`, `memory`, `network_rx`
and `network_tx`, so all four are read from Prometheus and `dhcore` serves
none of them. A custom metric with a `query` and no `manager` also goes to
Prometheus. Use `manager: dhcore` or `manager: prometheus` to choose the
source explicitly.

**Through Grafana.** When Prometheus is reachable only behind Grafana, `url`
is the data source proxy of Grafana, and the manager appends `/api/v1/...` to
it. On the IPCEI testbed:

```yaml
    - name: prometheus
      url: http://grafana.ipcei-testbed.internal/api/datasources/proxy/uid/prometheus
      credentials: {env: GRAFANA_BASIC_TOKEN}   # the encoded user:password
      auth: basic
```

The uid of a data source is listed by `GET <grafana>/api/datasources`.

### Queries

Placeholders are written `$name` or `${name}`, because PromQL uses braces
itself. Values are escaped for a double-quoted PromQL string.

| Placeholder | Value |
| --- | --- |
| `$run_id`, `$project` | The handle of the deployment |
| `$profile`, `$arch` | The target of the deployment |
| `$namespace`, `$pod`, `$node` | Discovery |
| Any other name | The `variables` option, which also overrides the values above |

**Discovery** runs once per manager, and only when a query needs `$namespace`,
`$pod` or `$node` that `variables` does not give. It is an instant query at
the end of the window. By default it uses the `memory` series of the built-in
set, for example:

```text
group by (namespace, pod, node) (container_memory_working_set_bytes{pod=~".*$run_id.*", container!=""})
```

The `discovery` option replaces this query, or turns discovery off when set
to null. When a label has several values (several pods), they are joined into
a regular expression such as `pod\-a|pod\-b`; use it with `=~`. When a
placeholder has no value, only the metrics that use it fail, and the reason
says why, for example `no value for $pod (discovery found no series ...)`.

**Built-in queries** serve `cpu`, `memory`, `network_rx` and `network_tx` on
DigitalHub. They use the cAdvisor series, which Core itself reads for its
resource metrics. A DigitalHub installation exposes them in one of two ways,
chosen with the `series` option:

| `series` | Series names | The run is found by | Seen on |
| --- | --- | --- | --- |
| `kubernetes` (default) | standard cAdvisor: `container_cpu_usage_seconds_total`, ... | the pod name, `d-<runtime>serve-<run id>-...`: `pod=~".*$run_id.*"`, as in Core's default configuration | the IPCEI testbed |
| `dhcore` | copies `dhcore_container_cpu_usage_seconds_total`, ... | the label `dhcore_run="$run_id"` | the development platform (the fixtures) |

| Name | Series (`kubernetes`) | Kind |
| --- | --- | --- |
| `cpu` | `container_cpu_usage_seconds_total` | counter of CPU seconds; its rate is in cores |
| `memory` | `container_memory_working_set_bytes` | gauge, in bytes |
| `network_rx` | `container_network_receive_bytes_total` | counter of bytes; its rate is in bytes/s |
| `network_tx` | `container_network_transmit_bytes_total` | as above |

For example, the built-in `cpu` with `series: kubernetes` is:

```text
max by (namespace, pod, container, node) (container_cpu_usage_seconds_total{pod=~".*$run_id.*", container!=""})
```

- **`container!=""`** leaves out the cgroup of the whole pod and the `pause`
  container. Each would count the containers twice. Core leaves them out too.
  The network is counted for the whole pod, so its queries have no container
  filter and keep one series per interface.
- **`max by (...)`** merges the copies of a series that more than one job
  scrapes. On the testbed, cAdvisor is scraped twice, by `kubelet` and by
  `kube-prometheus-stack-kubelet`. A sum would double every figure.
- Core reports `rate(...[2m])` of the counters, a two-minute average. This
  manager differentiates the raw counters inside the window.

`queries` replaces these, or adds other well-known names (`power`,
`gpu_utilization`, `gpu_memory`, `temperature`, ...). An entry is a string,
or `{query, kind}` when the kind differs from the usual one. A name that is
not well known is refused: a custom metric gives its query and unit in
`metrics.collect`.

When a query returns several series:

- for a well-known name, the series are summed by timestamp (the containers
  of the service). Counters are summed before they are differentiated, and the
  labels say `summed: <n>`. A single series keeps `namespace`, `pod`,
  `container` and `node`.
- for a custom metric, each series is kept with its labels. `combine` (`sum`,
  `avg`, `max`) reduces them in the collector.

### Time and counters

- **Clock.** The server time is read once with the query `time()`, which has
  millisecond precision. When the offset is at least 1 s:
  - the window is moved to the server clock;
  - the points are moved back to the driver clock;
  - the offset is reported as `clock_offset_s`.
- **Settling.** Prometheus evaluates each step of a range query from the latest
  sample it holds. A sample after the end of the window therefore cannot be
  told apart from an old one. Before it queries, the manager waits until the
  server clock is `settle_s` past the end of the window (one step by
  default). It waits at most `wait_timeout_s`; when that is not enough, every
  series notes it in `reason`.
- **Counters** are differentiated here, over the exact window. There is no
  server-side `rate()` over a fixed range that would reach before the run. A
  range query repeats the last value of a counter at every step until the next
  scrape, so the rate is taken between the points where the value changes:
  the increase between two updates over the time between them.
  - Rates between consecutive steps would give zeros followed by spikes about
    `scrape interval / step` times too high.
  - A counter that never changes inside the window has rate 0.
  - A reset (a drop) is skipped.
  - In `examples/json/prometheus_metrics.json`, the CPU counter changes about
    every 60-70 s at a step of 14 s. The mean of its rates matches the overall
    increase.
- **Points.** `step` sets the spacing (default `15s`). It is raised when the
  window would need more than the 11,000 points per series that Prometheus
  allows.

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `url` | `PROMETHEUS_URL` | The server, without `/api/v1` |
| `credentials` | `PROMETHEUS_TOKEN` when set | `{secret: NAME}`: the environment variable `NAME`, otherwise the DigitalHub secret `NAME` of the project (`project` inside the mapping overrides it). `{env: NAME}`: the variable only. A plain string means `{secret: ...}` |
| `auth` | `bearer`, or `basic` with `username` | `bearer`: `Authorization: Bearer <token>`. `basic`: with `username` the token is its password; without it the token is already the encoded `user:password` (a Grafana or ingress token) |
| `username` | — | The user of a basic authentication |
| `headers` | — | Extra HTTP headers |
| `verify_tls`, `ca_file` | `true`, — | TLS checks of the server certificate |
| `step` | `15s` | Step of the range queries: seconds, or `500ms`, `15s`, `1m`, `1h` |
| `settle_s` | one step | Wait after the end of the window, in server time |
| `wait_timeout_s` | 120 | Longest wait |
| `request_timeout_s` | 30 | Timeout of each HTTP request |
| `series` | `kubernetes` | The built-in queries: `kubernetes` or `dhcore` |
| `queries` | the built-in queries | Well-known names and their templates |
| `discovery` | the one of `series` | Discovery template; null turns it off |
| `variables` | — | More placeholder values, or fixed ones |
| `clock_sync` | `true` | Correct the clock offset |

The token is never written in the spec, because the spec ends up in the
results (`case`). Only a reference to it is: the name of an environment
variable or a secret.

### Verification

- **The `kubernetes` set** has been run against the testbed Prometheus through
  Grafana, on a running `tvm+serve` run:
  - `cpu`, `memory`, `network_rx` and `network_tx` came back `ok`, one series
    each, with the copies merged;
  - discovery found namespace, pod and node;
  - two custom metrics, one using `$pod` and one using `$node`, came back
    `ok` (roadmap M3.9).
- **The `dhcore` set** is checked against the fixtures:
  - the CPU counter is in `examples/json/prometheus_metrics.json`;
  - the memory series is the `__name__` of the memory entries in
    `examples/json/dh_core_metrics.json`.
- **The tests** use a fake Prometheus server.

## Recording results in DigitalHub: the `digitalhub` sink

`task_benchmark/impl/sink/digitalhub.py` (roadmap M5.4) writes each case result
to the platform. It is enabled in `output.sinks`, next to the file store. The
ways to write `output.sinks`, every option and the figures written are in
[sinks.md](sinks.md).

```yaml
output:
  dir: results
  sinks:
    - digitalhub
    # - {name: digitalhub, project: test-deploy, run: <job run id>, model_metrics: false}
```

Three channels, each optional and each failing alone (a failure is logged and
noted in `sink.last`, never raised):

- **artifact**: the whole result JSON with `log_artifact`, named
  `benchmark-{campaign}-{case_id}` (option `artifact_name`) and labelled with
  tool, campaign, case and status. Written for failed cases too.
- **run metrics**: the scalar figures with `run.log_metrics`, on the run of the
  `run` option (for example the benchmark job) or else on the serve run of the
  case, when the deployment is a DigitalHub one.
- **model metrics**: the same figures on the Model entity with
  `model.log_metrics`, keyed `<profile>.<metric>` (option `model_key`, with
  `{profile}`, `{runtime}`, `{name}`), when the model source is a `store://`
  model or the `model` option names one.

The figures: quality metrics, `latency_{end_to_end,request}_{mean,p50,p95,p99}_s`,
`throughput_rps`, `time_per_unit_s`, `error_rate`, `deploy_s`,
`first_request_s`, and `<metric>_<stat>` for each runtime metric with a single
ok series (`cpu_avg`, `memory_peak`, ...). Names keep only letters, digits,
`_`, `.`, `-`, because Core puts them in the URL path. Metrics are logged only
for results with status `ok`.

Sinks are created by `task-benchmark run` and by `examples/run_spec.py`.

## Legacy managers

The sections below describe the managers of `task_benchmark.legacy`, kept for
the old examples.

`MetricsManager` is an abstract interface for fetching pod or service metrics:

```python
collect_metrics(
	service_id: str,
	params: dict[str, Any] | None = None,
	*,
	window_from: int | None = None,
	window_to: int | None = None,
	metric_names: list[str] | None = None,
) -> JSONValue
```

`JSONValue` represents decoded JSON data: objects, arrays, strings, numbers,
booleans, or null. The response is not a serialized JSON string and does not
require a particular metrics schema. Concrete implementations define how the
identifier selects a pod or service and how measurements are collected.

`params` optionally supplies implementation-specific request parameters, such
as a time range or metric filters. Existing calls without `params` remain valid.

`window_from` and `window_to` are optional keyword-only inclusive Unix timestamp
bounds in seconds. Python `int` supports long integer values. Omit either bound
for an open-ended range. Boolean, string, or floating-point bounds are rejected;
`window_from` must not exceed `window_to`.

## MockupMetricsManager

The mock reads a fixed response from a JSON file at construction time:

```python
import json

from task_benchmark.legacy.metrics_manager import MockupMetricsManager

manager = MockupMetricsManager("examples/json/metrics.json")
metrics = manager.collect_metrics("my-pod-or-service")
serialized_metrics = json.dumps(metrics)
```

Run this example from the repository root, or supply an absolute file path.
The mock returns the same fixture for every non-empty identifier. It does not
contact a service, filter measurements, rewrite metadata, or update timestamps.
Optional `params` and `metric_names` are accepted but ignored by the mock.
Time bounds are validated but do not filter the mock's fixed fixture.
Each response is a deep copy so callers cannot mutate subsequent responses.
The fixture remains available even if its file is removed after construction.

The provided fixture contains CPU, requested CPU, memory, requested memory,
volume usage/count, and empty network measurement series. Its values and units
are preserved as supplied, without interpretation or aggregation.

Missing files and invalid JSON raise the standard file/JSON parsing exceptions
during construction. Empty service identifiers raise `ValueError`.

## DHCoreMetricsManager

`DHCoreMetricsManager` fetches a run's DHCore metrics over HTTP and converts the
matching series into the format defined in `json/metrics_schema.json`. The API
response must be a list of entries in the same format as
`examples/json/dh_core_metrics.json`:

```python
from task_benchmark.legacy.metrics_manager import DHCoreMetricsManager

manager = DHCoreMetricsManager()
metrics = manager.collect_metrics("949c8a888235496f875a1992bab1b32b")  # run_id
```

By default, the manager calls
`https://core.dev.atlas.fbk.eu/api/v1/-/test-hf/resource_metrics/runs/{run_id}`.
The run ID is URL-encoded before it is added to the path. To use a different
Core/project endpoint, pass its `/runs` prefix to the constructor or set
`DHCORE_RESOURCE_METRICS_RUNS_URL` to that prefix. `service_id` is the run ID;
entries are selected by exact entry ID or `pod`, `service`, `container`, or
`dhcore_run` label value. Unmatched entries are excluded; an identifier with
no matching entries raises `ValueError`.

`metric_names` optionally filters the returned metric series by exact name.
`None` keeps all series; an empty list selects none. For example:

```python
metrics = manager.collect_metrics(
    "949c8a888235496f875a1992bab1b32b",
    metric_names=["cpu", "memory"],
)
```

The request sends `Authorization: Bearer …` using `DHCORE_ACCESS_TOKEN` from
the process environment. If that variable is unset or empty, the manager reads
`dhcore_access_token` from the active environment section in
`~/.dhcore.ini` (selected by `current_environment`). It does not print or log
the token. If neither source provides a token, it raises `RuntimeError`; HTTP
errors such as an expired-token `401` are propagated, so refresh the local
environment with `dhcli refresh`.

The response contains the requested `service_id`, `window_from`, `window_to`,
and `metrics`. Nested DHCore `metrics` samples become `metric.values`, while
names, units, and summary statistics are preserved. Source metadata, quotas,
and other extra fields are omitted. No units are converted and no summaries
are recalculated.

When time bounds are provided, samples outside the inclusive window are removed.
Original summaries are replaced with `sum`, arithmetic `avg`, `max`, and `min`
computed from retained samples. Other source summary statistics are omitted
because they may no longer describe the selected window. Empty series have an
empty summary. Without bounds, original summaries are preserved unchanged.

```python
metrics = manager.collect_metrics(
	"949c8a888235496f875a1992bab1b32b",
	window_from=1791007803,
	window_to=1791011643,
)
```

Provided bounds are returned as the response window boundaries. Omitted bounds
are inferred from the minimum or maximum retained sample timestamp. Empty series
are preserved when other series provide the window. If no retained sample has
a timestamp and a bound must be inferred, the manager raises `ValueError` rather
than inventing a time window. With both bounds provided, an empty result uses
those bounds and contains empty values and summaries. Timestamps must be integer Unix timestamps;
measurement and summary values must be finite numbers.

`params` is currently ignored. HTTP errors, invalid JSON, and malformed API
responses raise errors rather than returning fabricated measurements.

Install the optional test dependencies and run the conversion tests, including
Draft 7 validation of the real fixture response:

```powershell
python -m pip install -e ".[test]"
python -m unittest discover -s tests -p test_dh_core_metrics_manager.py -v
```