# Deployment indicator design

Status as of 2026-12-08. This is a **proposal** for an extension of
`task-benchmark`. It builds on the benchmark framework described in
[framework-design.md](framework-design.md). Identifiers such as M2.7 refer to
[roadmap.md](roadmap.md); the steps of this document are numbered D1 to D6.
The platform side of the same extension is in
[platform-extension-design.md](platform-extension-design.md).

## 1. Purpose

The deployment indicator turns benchmark results into deployment choices. It
answers two questions:

1. **Placement.** Given one model and a set of constraints, which targets are
   the best to deploy it on?
2. **Selection.** Given an inference task, a set of candidate models and a set
   of constraints, which options are the best? An option is a model, a runtime
   and a resource configuration on a target.

Constraints cover performance, quality and resource limits: for example a
latency budget, a minimum accuracy, a memory cap and an energy budget.

## 2. Motivation

- **The result space is too large to read by hand.** Five models on three
  runtimes and four profiles, with two resource settings each, give 120 cases.
  Each case has a dozen figures.
- **The best choice depends on the deployment.** The same model may be the
  right one on a Jetson when latency matters and on a Raspberry Pi when energy
  matters. A fixed ranking of models cannot say that.
- **There is rarely one best option.** Quality, speed and consumption pull in
  different directions. A user needs the trade-offs shown, and the reasons.
- **Automation needs a decision it can read.** The platform extension creates
  a deployment from constraints. It needs a ranked, machine-readable answer
  with the exact configuration to apply.
- **The original design input names this component.** It lists its inputs: the
  benchmark results, the description of the cluster nodes and the constraints
  of the user.

## 3. Goals and non-goals

Goals:

- Answer both questions with one mechanism. Placement is selection with one
  candidate model.
- Recommend only what was measured. Anything estimated is labelled as such.
- Keep hard constraints apart from preferences. Constraints decide what is
  allowed; preferences order what remains.
- Explain every answer: why an option was chosen, why the others were
  rejected, and which benchmark cases support it.
- Stay useful when there is no answer. Say which constraint to relax when
  nothing fits, and which cases to benchmark when evidence is missing.
- Give the same answer from the library, the command line and a platform job.

Non-goals:

- Deploying. The indicator returns a recommendation; the platform extension
  applies it.
- Predicting performance on hardware or settings that were never benchmarked,
  in the first version.
- Scaling or moving services at run time.
- Solutions made of several models, such as a detector followed by a
  classifier. They come later.
- Training or optimising models.

## 4. Concepts

| Concept | Meaning |
| --- | --- |
| Option | A deployable combination: model, runtime, target profile, architecture, resource configuration and task parameters. |
| Runtime | The serving stack of an option: the platform function kind, such as `tvm` or `openinference`, with its build settings. |
| Evidence | The benchmark cases that measured an option. One case is an option at one load setting. |
| Request | What the user asks: candidates, expected workload, constraints and preferences. |
| Constraint | A condition an option must satisfy, such as a latency budget. |
| Preference | A figure to minimise or maximise among the options that satisfy the constraints. |
| Recommendation | The answer: ranked options, each with its configuration, expected figures, evidence and explanation. |

An option maps one-to-one to what the benchmark framework measures. The
resolved case of a result (framework design, section 7.2) holds every field of
an option. The indicator therefore needs no model of its own for what can be
deployed: the options are the cases that were benchmarked.

## 5. Architecture

```mermaid
flowchart LR
    subgraph IN["Inputs"]
        EV["Evidence:<br/>case results"]
        CL["Cluster description:<br/>cluster.json"]
        RQ["Request:<br/>candidates, workload,<br/>constraints, preferences"]
    end
    subgraph IND["Deployment indicator"]
        OB["Option builder"] --> FE["Feasibility filter"]
        FE --> RK["Ranker"]
        RK --> EX["Explainer"]
        FE --> GP["Gap planner"]
    end
    EV --> OB
    CL --> OB
    RQ --> FE
    RQ --> RK
    EX --> RC["Recommendation"]
    GP --> SP["Benchmark spec<br/>for missing cases"]
    RC --> U["User, report"]
    RC --> PX["Platform extension:<br/>create deployment"]
    SP --> BF["Benchmark framework"]
    BF --> EV
```

The indicator is a pure function of its three inputs. It deploys nothing and
starts no benchmark. The same inputs always give the same recommendation.

### 5.1 Inputs

**Evidence.** The indicator reads the case results of the benchmark framework
(result model version 2, M2.7), from a campaign directory or from the
artifacts of a platform project. The results table (M4.9) holds the same
figures, one row per case, and is what the indicator filters; the full case
result is read for the options it recommends. `model.json` stays supported as a reduced
input. It carries one average per figure, so constraints on percentiles, peaks
or intervals cannot be checked against it.

**Cluster description.** `json/cluster.json` describes the nodes behind each
profile: architecture targets, processors, memory, storage, bandwidth and
labels. Profile and target names are translated with the map of the benchmark
spec (M4.8). Labels carry what benchmarks cannot measure, such as an attached
camera or a location that satisfies a privacy rule.

**Request.** One document states the question:

```yaml
task: object-detection
candidates:                 # one model: placement. Several, or none: selection
  - store://<project>/model/onnx/yolo-nano:<id>
  - store://<project>/model/onnx/yolo-small:<id>

workload:
  rate: 5                   # requests per second at peak
  headroom: 0.7             # use at most this share of the measured capacity

require:                    # every line must hold
  - quality.map.lower >= 0.35
  - latency.request.p95 <= duration("200ms")
  - memory.peak <= quantity("2Gi")
  - energy_per_request <= 0.5
  - '"camera" in node.labels'

prefer:                     # in order of priority
  - minimize: energy_per_request
  - maximize: quality.map.value
tolerance: 0.05             # differences below 5% count as a tie

top: 3
```

- `candidates` selects the question. With no candidates, every model of the
  task that has evidence is considered.
- `require` and `prefer` are expressions over the attributes of section 5.2.
  They are written in the Common Expression Language (CEL), which the original
  design input proposed. CEL evaluates expressions and cannot run code, so a
  request from a user is safe to evaluate inside the platform.
- Values are in base units: seconds, bytes, watts, joules. The helpers
  `duration` and `quantity` parse the usual suffixes.

### 5.2 Option records

The option builder turns evidence into one record per option and load setting.
It keeps only what can be trusted:

- cases with status `ok`;
- cases not marked `device_shared`;
- cases whose model version, runtime and dataset still match what the request
  asks about.

Each record exposes the same attributes, whatever the task:

| Attribute | From the case result | Unit |
| --- | --- | --- |
| `quality.<metric>.value`, `.lower`, `.upper` | Quality metric and its interval | The metric's |
| `latency.request.mean`, `.p50`, `.p95`, `.p99`, `.max` | Request latency | s |
| `latency.end_to_end.mean` | Latency with client-side processing | s |
| `time_per_unit` | Request time per work unit; `rtf` for audio | s per unit |
| `throughput`, `work_rate` | Per-device figures at the measured concurrency | per s |
| `memory.avg`, `.peak`; `cpu.avg`, `.peak` | Runtime metrics of the service | bytes; cores |
| `gpu_memory.peak`, `gpu_utilization.avg` | Runtime metrics of the node, when collected | bytes; ratio |
| `power.avg`, `power.net` | Power, and power above the idle baseline | W |
| `energy_per_request` | Derived energy | J |
| `cold_start` | Time to ready plus the first request | s |
| `model.*`, `runtime.*`, `target.*`, `parameters.*` | The resolved case | — |
| `node.*` | The cluster description of the target profile | — |
| `evidence.rounds`, `evidence.age_days` | How much and how old the evidence is | — |

A figure that was not collected is absent. A constraint on an absent attribute
fails, and the explanation says the evidence is missing; it is not treated as
zero.

### 5.3 Decision pipeline

1. **Select candidates.** Keep the records of the requested task and models.
2. **Check constraints per request.** Evaluate `require` on every record. The
   reading is conservative: a quality floor is checked against the lower end
   of the interval when the request says `.lower`, and a memory cap against
   the peak.
3. **Derive capacity.** For each option, the capacity of one replica is the
   highest measured throughput among its records that passed step 2. A load
   setting under which latency breaks the budget does not count.
4. **Size.** The number of replicas is the workload rate divided by the
   capacity times the headroom, rounded up.
5. **Check the cluster.** The profile must exist, its nodes must support the
   architecture and carry the required labels, and the replicas must fit on
   the nodes of the profile.
6. **Rank.** Options that are worse than another on every preference are set
   aside. The rest are ordered by the preferences in priority order;
   differences below the tolerance count as ties and pass to the next
   preference.
7. **Explain.** Each ranked option gets its margins against every constraint,
   its evidence and its caveats. Each rejected option gets the first
   constraint it failed and by how much.
8. **Plan gaps.** Combinations of candidate model, runtime and profile with no
   evidence are listed, with a benchmark spec that would measure them.

When no option is feasible, the indicator reports the nearest misses: for each
constraint, how far it would have to be relaxed for an option to pass.

### 5.4 Recommendation

```yaml
status: ok                  # ok | no_feasible_option | insufficient_evidence
options:
  - rank: 1
    model: store://<project>/model/onnx/yolo-nano:<id>
    runtime: {kind: tvm, build: {arch: arm64}}
    target: {profile: jetson-orin, arch: arm64, resources: {mem: 1Gi}}
    parameters: {threshold: 0.25}
    replicas: 1
    expected:
      quality.map: {value: 0.38, lower: 0.36, upper: 0.40}
      latency.request.p95: 0.031
      memory.peak: 431000000
      energy_per_request: 0.16
    margins:
      - {constraint: 'latency.request.p95 <= duration("200ms")', margin: 0.85}
      - {constraint: 'quality.map.lower >= 0.35', margin: 0.03}
    evidence: [3f9a1c0e52b7, 81c2d07a9e14]
    caveats: ["quality margin is within one interval width"]
alternatives: []            # other options no worse on every preference
rejected:
  - option: {model: yolo-small, profile: raspberrypi5}
    failed: 'latency.request.p95 <= duration("200ms")'
    value: 0.412
missing:
  - {model: yolo-small, runtime: tvm, profile: jetson-orin}
gap_spec: gaps.yaml         # a benchmark spec for the missing cases
```

The first option carries everything needed to deploy it: model, runtime,
profile, architecture, resources, task parameters and replicas. Each value was
used in a benchmark case named under `evidence`.

### 5.5 Interfaces

```python
def recommend(request: Request, evidence: EvidenceSource,
              cluster: Cluster) -> Recommendation: ...
```

| Entry point | Use |
| --- | --- |
| Library | `recommend(...)`, for the platform extension and for tests |
| Command line | `task-benchmark recommend <request> --campaign <name> --cluster <file>` |
| Platform | A `python+job` function that reads the evidence of a project and logs the recommendation as an artifact |

The code lives in this repository as `task_benchmark/indicator/`, behind an
`indicator` extra. It depends on the result model and the cluster description
only, not on the run, case or orchestration layers.

### 5.6 What the indicator needs from the benchmark framework

The indicator can only choose among what was measured. Four of its needs were
added to the framework design and its roadmap for that reason:

| Need | Why | In the framework |
| --- | --- | --- |
| Serving runtime as a dimension | Selection compares the same model served in different ways | The `runtimes` of a spec, a dimension of the matrix (design 7.1 and 7.2; M4.2, M4.3) |
| Load as a dimension | Capacity under a latency budget needs several concurrency levels | `load` as a list of settings (design 7.1 and 7.2; M4.2, M4.3) |
| A flat results table | Fast filtering, and the comparison views of the platform extension | The results table, one row per case (design 7.5; M4.9, M6.4) |
| Device count per profile | Checking that replicas fit | The `count` of a node in `cluster.json` (design 7.1; M4.8) |

A resource configuration is a target: a spec may list one profile several
times with different resources.

## 6. Design decisions

- **Options are benchmarked cases.** The indicator invents no configuration.
  What it recommends was deployed and measured once already, so the platform
  extension can create it again from the evidence.
- **Constraints filter, preferences rank.** A single weighted score would hide
  a broken latency budget behind a good accuracy.
- **No weights by default.** Preferences are ordered, with a tolerance.
  Weights between seconds, joules and accuracy points have no natural value.
- **Conservative readings.** Percentiles, peaks and interval bounds are
  available to constraints, because averages hide the cases that hurt.
- **Capacity respects the constraints.** A throughput measured while latency
  exceeded the budget is not capacity.
- **Missing evidence is an answer.** The indicator returns the benchmark spec
  that would fill the gap. This closes the loop with the framework.
- **Explanations are output, not logs.** A recommendation that cannot be
  justified will not be trusted, and cannot be audited later.
- **Case results are the input.** `model.json` remains an export for other
  consumers; it is too coarse for percentile, peak and interval constraints.

## 7. High-level roadmap

| Step | Content | Result | Depends on |
| --- | --- | --- | --- |
| D1. Evidence and vocabulary | Option records from case results; the attribute vocabulary; the cluster model with the name map; the request schema with CEL | Records and requests can be loaded and validated | M2.7, M4.5, M4.8 |
| D2. Placement | Constraint check, ranking and explanation for one model; the command line; the report of nearest misses | Question 1 is answered for a benchmarked model | D1 |
| D3. Selection | Several models; runtime, resources and load as dimensions; capacity and replicas from the workload; alternatives | Question 2 is answered | D2, M4.3, M4.8, M4.9 |
| D4. Evidence gaps | Missing combinations; the generated benchmark spec; rules for stale evidence | A request with missing evidence returns what to benchmark | D3, M4.3 |
| D5. Platform function | The indicator as a platform job; the recommendation as an artifact | The platform extension can call it | D2, M5.3 |
| D6. Estimation | Estimates between measured points, clearly labelled; cost per profile; solutions of several models | Recommendations beyond what was measured | D3, usage experience |

D1 and D2 need only the result model and one campaign, so they can start as
soon as M2.7 and M4.5 are done. Energy constraints need M3.10, and interval
constraints need M2.11.

## 8. Open questions

- Is CEL the constraint language, or the `rule-engine` library that the
  original design input also names? This document assumes CEL.
- Who owns `cluster.json`, and can it carry the current availability of the
  devices, beyond their count?
- How are privacy and legal requirements expressed: as node labels, or as a
  separate policy source?
- How long does evidence stay valid? A new library version, a new runtime
  image or a changed device may each make old results unreliable.
- Is a cost per profile available, so that cost can be a preference?
