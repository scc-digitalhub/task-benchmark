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
| `network_rx` | `*-receive` | bytes/s | cumulative counters turned into rates, summed over interfaces; resets skipped |
| `network_tx` | `*-send` | bytes/s | as above |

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