# Sinks

A sink receives every case result of a campaign and writes it somewhere. The
result store under `output.dir` is always written. It is the `file` sink, and
it needs no entry. `output.sinks` lists the extra destinations:

```yaml
output:
  dir: results          # the file store: always written
  sinks: [digitalhub]   # extra destinations
```

Available sinks:

| Name | Writes | Extra |
| --- | --- | --- |
| `file` | The campaign store under `output.dir`. It is always written, so an entry for it is ignored. | — |
| `digitalhub` | Run metrics, the result as an artifact, and model metrics keyed by profile | `digitalhub` |

The extra is installed with `python -m pip install -e ".[digitalhub]"`.

## Writing `output.sinks`

`output.sinks` is a list. **Each entry is one sink**, and the options of an
entry apply to that sink only. The same sink can be written in three ways.

**1. Only the name:** the sink with its default options.

```yaml
output:
  sinks: [digitalhub]
```

```yaml
output:
  sinks:
    - digitalhub
```

**2. A mapping with `name` and the options next to it:**

```yaml
output:
  sinks:
    - name: digitalhub
      project: test-deploy
      model_metrics: false
```

On one line, the same entry reads:

```yaml
output:
  sinks:
    - {name: digitalhub, project: test-deploy, model_metrics: false}
```

**3. A mapping with the options under `options`:**

```yaml
output:
  sinks:
    - name: digitalhub
      options:
        project: test-deploy
        model_metrics: false
```

Forms 2 and 3 give the same sink. If an option appears in both places, the one
next to `name` wins. `kind` is accepted in place of `name`.

### A common mistake: the same sink listed twice

```yaml
output:
  sinks:
    - digitalhub                                         # one sink
    - {name: digitalhub, project: test-deploy, model_metrics: false}   # a second one
```

These are **two sinks**, not one sink and its options: every result is
written twice. For `digitalhub` this means:
- the artifact is uploaded twice;
- the metrics are overwritten with the same values.

Keep a single entry.

Two entries of the same sink are correct only when they mean to write to two
different places, for example two projects:

```yaml
output:
  sinks:
    - {name: digitalhub, project: test-deploy}
    - {name: digitalhub, project: benchmark-archive, run_metrics: false, model_metrics: false}
```

### Validation

The spec is checked before anything is deployed:

| Mistake | Error |
| --- | --- |
| Unknown name (`digitalhb`) | `output.sinks[0]: unknown sink 'digitalhb'. Available: digitalhub, file` |
| Entry that is neither a name nor a mapping | `output.sinks[0]: a sink is a name or a mapping with 'name' and its options` |
| Mapping without `name` | `output.sinks[0]: A component entry needs a name` |
| Unknown option (`projet`) | Raised when the sinks are created, still before the first deployment: `... unexpected keyword argument 'projet'. Did you mean 'project'?` |

## When the sinks are written

- **`task-benchmark run <spec>`** creates the sinks once, before the first
  case. It writes each result when its case ends, right after the file store.
- **`python examples/run_spec.py <spec>`** writes its own JSON files to
  `<output.dir>/<spec name>/`. It also builds a result for each case and passes
  it to the sinks:
  - status `ok`, or `failed` when the run was aborted;
  - the deployment, the run and the environment.

A failing sink never stops a campaign. The failure is logged with the sink name
and the case, and the next sinks and cases go on.

## The `digitalhub` sink

It writes a case result to DigitalHub through the SDK. Credentials and the Core
endpoint come from the SDK configuration, as for the provisioners: `~/.dhcore.ini`
or the environment set up with `dhcli`.

There are three channels. Each can be turned off, and each fails alone:

| Channel | Option | What | Where |
| --- | --- | --- | --- |
| Artifact | `artifact` | The whole result JSON, with `log_artifact` | In the project, named `benchmark-{campaign}-{case_id}` |
| Run metrics | `run_metrics` | The scalar figures, with `run.log_metrics` | On the `run` option, or else on the serve run of the case |
| Model metrics | `model_metrics` | The same figures keyed `<profile>.<metric>`, with `model.log_metrics` | On the Model entity of the source model |

- **Every result gets its artifact**, failed ones included.
- **Metrics are logged only for results with status `ok`.**
- The artifact is labelled `task-benchmark/tool`, `task-benchmark/campaign`,
  `task-benchmark/case` and `task-benchmark/status`, so it can be found with
  `list_artifacts(labels=...)`.

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `project` | The project of the deployment, or else the project of a `store://` model source | Where artifacts are logged and runs looked up |
| `run` | The serve run of the case (only for DigitalHub deployments) | The run that receives the metrics, for example the run of a benchmark job |
| `run_metrics` | `true` | Write the run metrics |
| `artifact` | `true` | Write the result artifact |
| `model_metrics` | `true` | Write the model metrics |
| `artifact_name` | `benchmark-{campaign}-{case_id}` | Template for the artifact name |
| `model` | The model `source` of the case, when it is `store://...` | The key of the Model entity to write to |
| `model_key` | `{profile}.{name}` | Template for the metric names on the model. It can use `{profile}`, `{runtime}` and `{name}` |

- **No project.** When a result has no project, the sink writes nothing for
  it and logs a warning. This happens when the case has no DigitalHub
  deployment, no `store://` model and no `project` option.
- **No run.** Without a run, the run metrics are skipped. This is the case for
  a local or static deployment with no `run` option.
- **Model that is not `store://`.** For a model source that is not a
  `store://` model, the model metrics are skipped.

Each skipped channel is noted in `sink.last`.

### The figures

| Metric | From |
| --- | --- |
| Quality metrics (`top1_accuracy`, `wer`, ...) | The evaluators |
| `latency_end_to_end_{mean,p50,p95,p99}_s`, `latency_request_{mean,p50,p95,p99}_s` | Client-side latency |
| `throughput_rps`, `time_per_unit_s`, `error_rate` | The run |
| `<metric>_<stat>`, e.g. `cpu_avg`, `memory_peak`, `network_rx_avg` | Runtime metrics with exactly one `ok` series. Several labelled series of one name (e.g. one per GPU) have no single figure and are left out |
| `deploy_s`, `first_request_s` | The case lifecycle |

Names keep only letters, digits, `_`, `.` and `-`: Core puts the metric name in
the URL path, so `top1/accuracy` becomes `top1_accuracy`. Values that are not
finite numbers are left out.

On the model, the profile prefix keeps the figures of each device apart. One
model collects them all: `cpu.top1_accuracy`, `raspberrypi5.top1_accuracy`,
`jetson-orin.latency_request_p95_s`, ... Add `{runtime}` to `model_key` when
the same model is served by more than one runtime.

### Examples

Everything, with defaults. This is the usual case with `digitalhub-tvm`:

```yaml
output:
  sinks: [digitalhub]
```

Only the artifact, in a separate project:

```yaml
output:
  sinks:
    - name: digitalhub
      project: benchmark-archive
      run_metrics: false
      model_metrics: false
```

The metrics of a benchmark job, on the job run, with runtime and profile on the
model:

```yaml
output:
  sinks:
    - name: digitalhub
      run: 3f0c9a...            # the identifier of the job run
      model_key: "{runtime}.{profile}.{name}"
```

## A new sink

A sink is a class with a `name` and a method `write(result: CaseResult)`. Its
constructor takes the options of the entry as keyword arguments. Two ways to
make it available:

- **Register it** under `sink` in `task_benchmark/core/registry.py`, with the
  extra it needs if any. It can then be named in the spec.
- **Give its import path** in the spec. Such a name is not checked against the
  registry:

  ```yaml
  output:
    sinks:
      - {name: "my_package.sinks:SlackSink", channel: "#benchmarks"}
  ```

`write` should not raise for problems with its destination. Log them instead:
the campaign catches and logs whatever escapes anyway, but a sink that keeps
writing what it can is more useful.
