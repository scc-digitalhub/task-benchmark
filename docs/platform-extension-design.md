# DigitalHub extension for task-based model management and deployment

Status as of 2026-12-08. This is a **proposal** for an extension of the
DigitalHub platform. It builds on the benchmark framework
([framework-design.md](framework-design.md)) and on the deployment indicator
([deployment-indicator-design.md](deployment-indicator-design.md)). Identifiers
such as M6.2 refer to [roadmap.md](roadmap.md), and D1 to D6 to the indicator
document; the steps of this document are numbered E1 to E5.

Platform facts are taken from the knowledge base of DigitalHub 0.16. Points
that it does not cover are listed as open questions in section 8.

## 1. Purpose

The extension makes the inference task the organising idea for models inside
DigitalHub. It does four things:

1. groups models around inference tasks;
2. benchmarks a model when it is added;
3. shows benchmark results, with comparison across several dimensions;
4. creates the inference deployment of a model from constraints, configuring
   the function and its run automatically.

**A note on the word "task".** DigitalHub already uses *task* for the pairing
of a function kind and an action, such as `python+job`. This document says
**inference task** for a kind of problem, such as `object-detection`, and
*platform task* for the DigitalHub entity.

## 2. Motivation

- **Models are organised by format, not by purpose.** A Model entity has a
  kind such as `sklearn`, `huggingface` or `model`. Nothing says which problem
  it solves, so two models for the same problem cannot be found or compared
  together.
- **Benchmarking is manual.** The benchmark framework runs from a spec that
  someone has to write and submit. A model added to a project stays unmeasured
  until somebody remembers to do it.
- **Results are scattered.** A campaign leaves artifacts and run metrics.
  Comparing five models on four devices means opening many documents.
- **Deployment is a set of manual choices.** The user picks the runtime, the
  profile and the resources by hand, usually without looking at the
  measurements. The deployment indicator can make that choice, but nothing
  applies its answer.
- **The pieces exist.** The platform has model entities, serving runtimes,
  hardware profiles, triggers, artifacts and metrics. The extension connects
  them; it does not replace them.

## 3. Goals and non-goals

Goals:

- A model belongs to an inference task, and the platform can list and compare
  the models of a task.
- Adding a model to an inference task leads to its benchmark without further
  action, within a budget the project controls.
- Results are visible in one place, comparable by model, version, runtime,
  profile, resources, load and time.
- A user states an inference task, optionally a model, and constraints. The
  extension proposes a deployment and creates it after approval.
- Every deployment it creates can be traced back to the recommendation and to
  the benchmark cases behind it.
- The first version works on the platform as it is, without changes to Core.

Non-goals:

- Training models, or managing datasets beyond those used for benchmarks.
- Scaling, moving or replacing services at run time. A changed recommendation
  is reported; it does not redeploy by itself.
- Deploying solutions made of several models.
- Replacing the access control of the platform.

## 4. Concepts

| Concept | Meaning | On the platform |
| --- | --- | --- |
| Inference task | A kind of problem from the task catalogue of the benchmark framework | A label on models, and a task profile |
| Task profile | What a project wants measured for an inference task: datasets, targets, runtimes, load settings, metrics and a budget | An artifact holding a YAML document |
| Model card | What the benchmark needs to know about a model: format, tensors, adapter, label space, served name | The spec of the Model entity |
| Evidence | The benchmark results of a model | Artifacts, run metrics, a results table and metrics on the model |
| Recommendation | The answer of the deployment indicator to a request | An artifact |
| Managed deployment | A serving function and run created by the extension | A function and a serve run, with labels that record their origin |

## 5. Architecture

```mermaid
flowchart TB
    subgraph UI["User side"]
        CLI["dhcli and SDK"]
        DASH["Results and comparison views"]
    end
    subgraph EXT["Extension"]
        CAT["Catalogue:<br/>tasks, profiles, model cards"]
        REC["Reconciler:<br/>what is not yet benchmarked"]
        RES["Results publisher"]
        DEP["Deployer:<br/>manifests, apply, verify"]
    end
    subgraph LIB["task-benchmark"]
        BF["Benchmark framework"]
        IND["Deployment indicator"]
    end
    subgraph DH["DigitalHub Core"]
        MOD["Models"]
        TRG["Triggers"]
        RUN["Functions and runs"]
        ART["Artifacts, dataitems, metrics"]
    end
    EDGE["Edge devices"]
    CLI --> CAT
    MOD --> TRG
    TRG --> REC
    CAT --> REC
    REC --> BF
    BF --> RUN
    RUN --> EDGE
    BF --> RES
    RES --> ART
    ART --> DASH
    ART --> IND
    CLI --> DEP
    DEP --> IND
    DEP --> RUN
```

The extension has four parts, one per capability. Each is a thin layer: the
measuring is done by the benchmark framework, the choosing by the deployment
indicator, and the storing and running by the platform.

### 5.1 Grouping models around inference tasks

**Membership is a label.** A model joins an inference task through a label on
the Model entity, `inference-task:<name>`, in the `key:value` form the
platform recommends for labels. A label can be added to an existing model
without creating a new version of it.

**The model card is part of the version.** The benchmark needs facts that
belong to the weights: the format, the adapter that prepares requests, the
label space and the served name. They go into the model spec, so they are
versioned with the model. Every model kind has a `parameters` map for them.
The `onnx` kind of the TVM runtime also records the input and output tensors,
which the adapter can be checked against:

```yaml
kind: onnx
name: yolo-nano
metadata:
  labels:
    - inference-task:object-detection
spec:
  path: s3://<bucket>/<project>/model/yolo-nano/model.onnx
  inputs: [{name: images, datatype: FP32, shape: [1, 3, 640, 640]}]
  parameters:
    inference:
      adapter: yolo-detection        # or task-inference for task-level services
      label_space: coco-80
      served_name: yolo-nano
```

**The task profile says what to measure.** One document per inference task and
project states the benchmark the project wants:

```yaml
inference_task: object-detection
dataset: {loader: coco-detection, source: store://<project>/dataitem/..., max_samples: 500}
targets:
  - {profile: jetson-orin, arch: arm64}
  - {profile: raspberrypi5, arch: arm64_pi5, resources: {mem: 1Gi}}
runtimes:                            # how each model kind can be served
  onnx: [{provisioner: digitalhub-tvm}, {provisioner: digitalhub, function: onnx-serve}]
load:
  - {pattern: sequential, min_duration_s: 120}
  - {pattern: concurrent, concurrency: 4, min_duration_s: 120}
metrics: [cpu, memory, power]
budget: {max_cases_per_run: 12}
```

A task profile plus the models of the task is a complete benchmark spec. The
catalogue component validates both: the inference task must exist in the
catalogue of the framework, and the adapter of a model must serve that task.

### 5.2 Benchmarking when a model is added

The extension does not react to an event with a one-off benchmark. It
**reconciles**: it compares what should be measured with what has been.

```mermaid
flowchart LR
    T1["Lifecycle trigger:<br/>a model becomes READY"] --> R["Reconciler job"]
    T2["Scheduler trigger:<br/>nightly"] --> R
    T3["Manual run"] --> R
    R --> W["Wanted cases:<br/>models of the task<br/>x runtimes x targets x load"]
    R --> H["Cases with an ok result"]
    W --> P["Plan = wanted - measured,<br/>cut to the budget"]
    H --> P
    P --> O["Orchestrator:<br/>digitalhub-jobs"]
    O --> S["Results in the platform"]
```

- **Wanted cases** come from the task profiles and the labelled models. They
  are resolved exactly as in the benchmark framework, so each has the same
  case identifier as its result.
- **The plan** holds the wanted cases without an `ok` result. This is the
  resume mechanism of the framework (M4.5); the reconciler adds nothing to it.
- **The orchestrator** runs the plan. The first one is `digitalhub-jobs`
  (M6.2), which already keeps one case per device.

Reconciling has three advantages over reacting to single events:

- It is idempotent. Running it twice does nothing the second time.
- It covers more than new models. A new profile, a new dataset or a changed
  task profile produces missing cases in the same way.
- It needs little from the trigger. The trigger only wakes the reconciler, so
  a lifecycle trigger on models, a scheduled trigger and a manual run are
  interchangeable.

Two guards keep automatic benchmarking from occupying the edge devices:

- **Budget.** A reconciler run plans at most the number of cases set in the
  task profile. The rest wait for the next run.
- **One reconciler at a time.** A new run that finds a campaign in progress
  for the same inference task ends without planning.

### 5.3 Results and comparison

The results publisher writes each result at four levels, from the most
detailed to the most convenient. The first three are what the sink and the
report function of the benchmark framework already produce (M5.4, M4.9, M6.4);
the publisher adds nothing to their content:

| Level | Stored as | Used for |
| --- | --- | --- |
| Full case result | Artifact | Audit, the deployment indicator |
| Scalar figures of a case | Metrics on the benchmark run | The run view of the console |
| Results table: one row per case | Dataitem of kind `table` | Comparison views, queries, other tools |
| Summary per model and profile | Metrics on the Model entity | The model view of the console |

The results table is the basis of every view. Its columns are the dimensions
of a case and its figures: model, version, inference task, runtime, profile,
architecture, resources, load, dataset, quality metrics, latency percentiles,
throughput, memory, power, energy per request, and the date.

| View | Question it answers | Form |
| --- | --- | --- |
| Task overview | Which models of this task were measured where, and how good are they? | A grid of models by profiles, coloured by the primary metric |
| Model detail | How does this model behave on each device? | A table per profile, with the spread between rounds |
| Trade-off | Which options are worth considering? | A scatter of quality against latency or energy, with the non-dominated options marked |
| Dimension comparison | What changes with the runtime, the resources or the load? | Bars for one figure, grouped by the chosen dimension |
| Constraint explorer | What fits my limits? | The constraints of the deployment indicator applied to the table, with rejected options greyed out and the reason shown |
| History | Did a new version get better or worse? | One figure over model versions |

In the first stage the views are a dashboard application, served in the
project as a platform service that reads the results table. Later they can
become pages of the console (section 5.5).

### 5.4 Deployment from constraints

```mermaid
sequenceDiagram
    participant U as User
    participant D as Deployer
    participant I as Deployment indicator
    participant C as DigitalHub Core
    participant S as Service
    U->>D: inference task, model or candidates, constraints
    D->>I: request, evidence, cluster description
    I-->>D: recommendation
    D-->>U: proposed manifests and explanation
    U->>D: approve
    D->>C: create function and serve run
    C->>S: start on the chosen profile
    D->>S: wait until ready, send a test request
    D->>C: label the deployment with its origin
    D-->>U: endpoint and expected figures
```

**The deployer applies what was measured.** The first option of a
recommendation names its evidence. The result of that case records how its
service was started: the function kind, the model artifact, the profile, the
resources and the task parameters. The deployer creates the same function and
run again. It differs from the benchmark in three ways only: the service is
not stopped, the number of replicas follows the recommendation, and the labels
mark it as a managed deployment.

This is what configures the runnable automatically: the user gives constraints,
and the function kind, `spec.profile`, `spec.resources` and `spec.replicas` of
the run follow from the recommendation.

**One mapper per runtime.** Turning an option into manifests depends on the
function kind. Each kind has a mapper, and the mapper is the code the
benchmark provisioner already uses to start a service of that kind:

| Runtime | Function and action | Model given as |
| --- | --- | --- |
| TVM | `tvm+serve` | The compiled model of the target architecture |
| Open Inference | `openinference+serve` | A reference passed to the Python handler of the function, which loads the model |
| Hugging Face | `huggingfaceserve+serve` | The `path` of the function, as a `store://` reference to the model entity |

**Propose first, apply on approval.** The deployer has two modes. *Propose*
writes the function and run manifests as YAML, with the explanation of the
indicator, and changes nothing. *Apply* creates them. Proposing is the
default, and the manifests can also be applied by hand with `dhcli`.

**Verify.** After the service is ready, the deployer sends one request of the
inference task and checks the response shape. An optional short benchmark
compares the latency of the new service with the expected figure.

**Record the origin.** The function and the run get labels that name the
extension, the inference task and the recommendation. When later evidence
changes the recommendation, the extension can list the deployments it affects.
It reports them; it does not redeploy.

**When evidence is missing.** If the indicator answers
`insufficient_evidence`, the deployer offers to run the benchmark spec the
indicator returned, and to continue when the results are in.

### 5.5 Packaging stages

The extension can be delivered in three stages. Each works on its own, and
each later stage keeps the data of the earlier ones.

| Stage | What it is | Needs from the platform |
| --- | --- | --- |
| A. Project kit | Platform functions for the reconciler, the publisher, the indicator and the deployer; triggers; the label and model card conventions; the dashboard as a platform service. Installed into a project from manifests. | Nothing new |
| B. Tooling | Commands and SDK helpers: register a model for a task, show results, request a deployment | Nothing new |
| C. Native | Inference tasks and managed deployments as first-class objects in Core and in the console; a function kind whose serve action takes an inference task and constraints, and resolves the runnable through the indicator | Changes to Core and the console, to be designed with their maintainers |

Stage A is the target of the roadmap below. Stage C is a direction, not a
plan: it should be decided after stage A has been used.

## 6. Design decisions

- **Use what the platform has.** Labels, model parameters, artifacts,
  dataitems, metrics, triggers and functions cover the first version. A new
  entity kind is justified only when these prove too weak.
- **Membership is a label, the model card is in the spec.** Membership may
  change without a new model version; the adapter and label space belong to
  the weights.
- **Reconcile, do not react.** Comparing wanted with measured cases is
  idempotent and covers new models, profiles and datasets alike.
- **Case identifiers are the join key.** Wanted cases, results, table rows,
  evidence and deployments all refer to the same identifier.
- **A budget on automatic benchmarks.** Edge devices are few and shared.
- **One table for all views.** A dataitem can be read by the dashboard, by a
  query and by other tools.
- **Deploy what was measured.** A deployment that repeats a benchmarked
  configuration has figures behind it; an invented one does not.
- **A person approves a deployment.** Automatic configuration is not automatic
  release.
- **The extension holds no logic of its own for measuring or choosing.** Those
  stay in the benchmark framework and the deployment indicator, where they can
  be tested without a platform.

## 7. High-level roadmap

| Step | Content | Result | Depends on |
| --- | --- | --- | --- |
| E1. Catalogue | The label and model card conventions; the task profile schema; validation; a command to register a model for an inference task | The models of a task can be listed, and a spec can be generated from a task profile | M2.5, M4.2 |
| E2. Automatic benchmarking | The reconciler as a platform function; scheduler and lifecycle triggers; the budget and the single-run guard | A model added to a task is benchmarked without further action | E1, M6.2 |
| E3. Results and views | The results publisher with the results table; the dashboard with the task overview, model detail and trade-off views | Results of a task are compared in one place | E2, M4.9, M5.4, M6.4 |
| E4. Deployment from constraints | The deployer in propose mode, then apply and verify; origin labels; the constraint explorer view | A deployment is created from an inference task and constraints | E3, D2, D5 |
| E5. Selection and upkeep | Selection among several models and runtimes; the history view; the report of deployments affected by new evidence | Question 2 of the indicator is available in the platform | E4, D3, D4 |
| Later. Native integration | Stage C of section 5.5 | Inference tasks in Core and the console | A decision after E4 |

E1 can start once the task definition (M2.5) and the spec (M4.2) exist. E2
needs the `digitalhub-jobs` orchestrator, so it follows milestone M6 of the
benchmark roadmap. E4 is the first step that needs the deployment indicator.

## 8. Open questions

- **What does a lifecycle trigger pass to the run it starts?** The trigger has
  a key to watch and a fixed template. If the run cannot learn which model
  changed, or if a key cannot match all models of a project, the scheduled
  reconciler still covers the need, with a delay.
- **Which states does a Model entity go through?** The trigger lists
  `CREATED`, `UPLOADING`, `READY`, `ERROR` and `DELETED`; the reconciler
  should start on `READY`.
- **Can the console be extended with new pages**, and how? This decides
  between the dashboard service and native views.
- **Is changing a label on a model free of a new version**, as section 5.1
  assumes?
- **Who may start benchmarks on shared edge devices?** The budget limits one
  project; several projects on the same devices need a common rule.
- **How is the model card filled?** By the user at registration, or read from
  the model file where the format carries the information.
- **Does stage C fit the way Core builds runnables?** This needs the Core
  maintainers.
