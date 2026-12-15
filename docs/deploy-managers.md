# Deploy Managers

## DHCoreDeployManager

`DHCoreDeployManager` creates a new run for each requested deployment profile,
using the source run's function, action, and run specification. The source run
is not modified. It waits for each new run's service endpoint and returns the
URLs in profile order:

```python
from task_benchmark.legacy.deploy_manager import DHCoreDeployManager

manager = DHCoreDeployManager()
service_urls = manager.deploy(
    id_project="my-project",
    id_run="source-run-id",
    profiles=["small", "large"],
)
```

Install the project's optional DigitalHub dependencies with
`python -m pip install -e ".[digitalhub]"`. The SDK uses the locally configured
DigitalHub environment. The `id_project` value is the project name expected by
the SDK. The source run must reference a function and use a run kind containing
an action, such as `python+serve` or `container+serve`. The source run's
function reference is resolved at its recorded version. All source run
specification fields except its task, function reference, and original profile
are passed to each new run; the selected profile overrides the source profile.

If a created run does not expose a service URL, `deploy()` raises `RuntimeError`
instead of returning an incomplete result. DigitalHub API and SDK errors are
propagated to the caller.

### TVM: `deployTVM`

`deployTVM(yml_file)` reads a TVM deployment plan, loads its `project`, and
creates the configured `tvm` Function from the YAML `function` name and `model`
reference using ONNX format. It runs the build action once with `build-resources`,
compiles each
`targets` entry with its `target_architecture`, matching `tag`, and compile
resources, then serves each `nodes` entry with its profile, model reference,
served name, and run resources. It returns a list of
`(profile, target_architecture, service_url)` tuples in the order of `nodes`.

The compile-resource key may be spelled `compile-resources` or
`complile-resources` (the spelling used in `yml/dh_tvm.yml`). After each compile
run the Function is refreshed and the model served is
`status.compiled_models[<compile run id>].compiled_so`; a missing entry or
path is an error. Each node's `target_architecture` must have a
matching entry under `targets`.

Install the SDK and TVM runtime plugin with
`python -m pip install -e ".[digitalhub]"`, then:

```python
from task_benchmark.legacy.deploy_manager import DHCoreDeployManager

deployments = DHCoreDeployManager().deployTVM("yml/dh_tvm.yml")
```

The method waits for build and compile completion. It starts each service run
without blocking, then polls its refreshed state until it reaches `RUNNING` or
`ERROR`. `timeout_seconds` controls the per-service timeout and defaults to 30
seconds; expiration raises `TimeoutError`. `ERROR` raises `RuntimeError`.
Failures from the SDK/Core are propagated; missing compiled models or service
URLs raise explicit errors.

`stop_run(project, run_id)` retrieves a run through the DigitalHub SDK and calls
its `stop()` method. The TVM benchmark invokes it after each benchmark, including
when validation or inference raises an exception.

Use `open_inference_service(...)` to access a deployed TVM service for
Open Inference requests. The context manager yields `(metadata_url, metadata)`;
with its default `use_port_forward=True`, it starts and cleans up the `dhcli`
port-forward process for the service. Set `use_port_forward=False` when the
service URL is directly reachable. `extract_run_id()` and
`open_inference_base_url()` are static helpers for parsing the service URL and
building its Open Inference metadata endpoint.
