# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""``digitalhub-tvm`` provisioner: build, compile and serve with TVM in DigitalHub.

Design sections 6.2 and 10.3, roadmap M3.5. Preparation follows the TVM
runtime of DigitalHub:

1. ``tvm+build`` turns the source model (ONNX or TFLite) into a Relax IR;
2. ``tvm+compile`` compiles that IR, received as ``ir_model_path``, for one
   architecture;
3. ``tvm+serve`` serves the compiled model (``so_model_path``) over Open
   Inference v2.

The model a build or compile run produced is found the same way for both:

- first in the run outputs: ``ir_module`` for build, ``compiled_so`` for
  compile;
- otherwise in the status of the function, under the run identifier:
  ``function.status.compiled_models[<run id>]``, field ``ir_model`` for
  build, ``compiled_so`` for compile.

A run that names its model in neither place fails the preparation.

Preparation is idempotent by lookup. Each published model gets a label
derived from the source model, the architecture and the settings, and
``prepare`` looks for that label before it builds or compiles. The lookup
works across processes and platform jobs, so a second campaign over the same
models only deploys.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, ClassVar, Literal

from task_benchmark.core.deployment import Deployment, ModelRef, PreparedModel, Target
from task_benchmark.core.metrics_manager import MetricsManager
from task_benchmark.core.provisioner import LABEL_CAMPAIGN, LABEL_TOOL, TOOL_NAME, Provisioner
from task_benchmark.impl.provisioner.digitalhub_common import (
    EndpointAccess,
    encode_labels,
    field_of,
    run_outputs,
    sdk,
    stop_run,
    sweep_serve_runs,
    wait_for_completion,
    wait_for_service,
)

logger = logging.getLogger(__name__)

FUNCTION_KIND = "tvm"
SERVE_RUN_KIND = "tvm+serve:run"
#: Labels on the models that preparation published, used to find them again.
LABEL_IR = "task-benchmark/tvm-ir"
LABEL_SO = "task-benchmark/tvm-so"

_SO_KEY = re.compile(r"^store://[^/]+/model/tvm-so/[^/:]+:[^/]+$")
_SERVED_NAME = re.compile(r"^[a-zA-Z0-9]([a-zA-Z0-9._-]*[a-zA-Z0-9])?$")


def settings_digest(data: Mapping[str, Any]) -> str:
    """A short, stable hash of settings: equal settings give equal names."""
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def function_name(model_name: str) -> str:
    """A DigitalHub entity name from a model name."""
    name = re.sub(r"[^a-z0-9-]+", "-", model_name.lower()).strip("-")
    if not name:
        raise ValueError(f"Cannot derive a function name from model '{model_name}'")
    return name[:63]


class DigitalHubTvmProvisioner(Provisioner):
    """Prepares a model with TVM and serves it on a DigitalHub profile.

    Options, from the runtime entry of the spec:

    - ``project``: the DigitalHub project (required);
    - ``function``: the name of the TVM function; by default derived from the
      model name;
    - ``build``: settings of ``tvm+build``: ``resources`` and the build
      options of the runtime (``simplify``, ``target_opset``, ...);
    - ``compile``: settings of ``tvm+compile``: ``resources``, the compile
      options (``opt_level``, ``target``, ...) and ``by_arch``, overrides per
      architecture;
    - ``serve``: settings of ``tvm+serve``: ``resources`` (the target's own
      resources take precedence), ``replicas``, ``workers``, ...;
    - ``protocol``: ``http`` (default) or ``grpc``, the protocol of the
      deployment and so the default transport;
    - ``access`` and its options: see
      :class:`~task_benchmark.impl.provisioner.digitalhub_common.EndpointAccess`;
    - ``metrics_manager``: the default source of runtime metrics, ``dhcore``
      (Core resource metrics of the serve run); none with ``null``.
      ``metrics_options`` go to its constructor (``wait_timeout_s``, ...);
    - ``reuse``: look for earlier build and compile output (default true);
    - ``build_timeout_s``, ``compile_timeout_s``, ``deploy_timeout_s``:
      limits of each wait; ``connect_timeout_s`` for the endpoint.

    The architecture to compile for is ``targets[].arch``; the profile to
    serve on is ``targets[].profile``. A model whose source is already a
    ``tvm-so`` model is served as it is.
    """

    name: ClassVar[str] = "digitalhub-tvm"

    def __init__(
        self,
        *,
        project: str,
        function: str | None = None,
        build: Mapping[str, Any] | None = None,
        compile: Mapping[str, Any] | None = None,
        serve: Mapping[str, Any] | None = None,
        protocol: Literal["http", "grpc"] = "http",
        access: str = "port-forward",
        local_port: int = 0,
        dhcli: str | None = None,
        port_forward_args: Sequence[str] = (),
        domain: str | None = None,
        cluster_domain: str | None = None,
        scheme: str = "http",
        grpc_port: int | None = None,
        reuse: bool = True,
        metrics_manager: str | None = "dhcore",
        metrics_options: Mapping[str, Any] | None = None,
        build_timeout_s: float = 1800.0,
        compile_timeout_s: float = 3600.0,
        deploy_timeout_s: float = 600.0,
        connect_timeout_s: float = 60.0,
        **options: Any,
    ) -> None:
        super().__init__(**options)
        if not project:
            raise ValueError("digitalhub-tvm needs a 'project'")
        if protocol not in ("http", "grpc"):
            raise ValueError("protocol must be 'http' or 'grpc'")
        self.project = project
        self.function = function
        self.build = dict(build or {})
        self.compile = dict(compile or {})
        self.serve = dict(serve or {})
        self.protocol = protocol
        self.reuse = bool(reuse)
        self.metrics_manager_name = metrics_manager
        self.metrics_options = dict(metrics_options or {})
        self.build_timeout_s = build_timeout_s
        self.compile_timeout_s = compile_timeout_s
        self.deploy_timeout_s = deploy_timeout_s
        self.access = EndpointAccess(
            access=access,  # type: ignore[arg-type]
            local_port=local_port,
            dhcli=dhcli,
            port_forward_args=port_forward_args,
            domain=domain,
            cluster_domain=cluster_domain,
            scheme=scheme,
            grpc_port=grpc_port,
            connect_timeout_s=connect_timeout_s,
        )
        self._functions: dict[str, Any] = {}
        self._active: set[str] = set()  # serve runs of cases still running
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    @staticmethod
    def _split(settings: Mapping[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Resources and the remaining run options."""
        options = dict(settings)
        resources = options.pop("resources", None)
        options.pop("by_arch", None)
        return (dict(resources) if resources else None), options

    def _compile_settings(self, arch: str) -> dict[str, Any]:
        settings = {k: v for k, v in self.compile.items() if k != "by_arch"}
        settings.update(dict((self.compile.get("by_arch") or {}).get(arch) or {}))
        return settings

    def _build_key(self, model: ModelRef) -> str:
        _, options = self._split(self.build)
        return settings_digest({"source": model.source, "format": model.format, "build": options})

    def _compile_key(self, model: ModelRef, arch: str) -> str:
        _, options = self._split(self._compile_settings(arch))
        return settings_digest({"ir": self._build_key(model), "arch": arch, "compile": options})

    # ------------------------------------------------------------------
    # Platform entities
    # ------------------------------------------------------------------

    def _function_for(self, model: ModelRef) -> Any:
        """The TVM function of the model: the latest one on the same source, or a new one."""
        name = self.function or function_name(model.name)
        with self._lock:
            cached = self._functions.get(name)
            if cached is not None and field_of(cached.spec, "model") == model.source:
                return cached
            dh = sdk()
            function = None
            try:
                existing = dh.get_function(name, project=self.project)
                if existing.kind == FUNCTION_KIND and field_of(existing.spec, "model") == model.source:
                    function = existing
            except Exception:  # noqa: BLE001 - the SDK raises when the function does not exist
                function = None
            if function is None:
                logger.info("Creating TVM function '%s' in project '%s'", name, self.project)
                kwargs: dict[str, Any] = {"model": model.source}
                if model.format and not _SO_KEY.match(model.source):
                    kwargs["format"] = model.format
                function = dh.new_function(project=self.project, name=name, kind=FUNCTION_KIND, **kwargs)
            self._functions[name] = function
            return function

    def _find_model(self, kind: str, label: str) -> Any | None:
        """The newest model of ``kind`` that carries ``label``, if any."""
        if not self.reuse:
            return None
        found = [
            model
            for model in sdk().list_models(project=self.project, kind=kind, labels=[label], versions="all")
            if label in (field_of(model.metadata, "labels") or [])
        ]
        if not found:
            return None
        return max(found, key=lambda m: str(field_of(m.metadata, "updated") or field_of(m.metadata, "created") or ""))

    def _label_model(self, key: str, label: str) -> None:
        """Mark a published model so that the next ``prepare`` finds it."""
        try:
            model = sdk().get_model(key)
            model.add_labels([label])
            model.save(update=True)
        except Exception as exc:  # noqa: BLE001 - the model is usable; only reuse is lost
            logger.warning("Could not label model %s with %s; it will not be reused: %s", key, label, exc)

    @staticmethod
    def _refresh(function: Any) -> None:
        try:
            function.refresh()
        except Exception as exc:  # noqa: BLE001 - read what the object holds
            logger.warning("Could not refresh function %s: %s", getattr(function, "key", "?"), exc)

    def _produced_model(self, function: Any, run: Any, output: str, field: str, what: str) -> str:
        """The model a build or compile run produced.

        First the run output ``output``; otherwise the field ``field`` of
        ``function.status.compiled_models[<run id>]``.
        """
        key = run_outputs(run).get(output)
        source = f"output '{output}'"
        if not isinstance(key, str) or not key.strip():
            self._refresh(function)
            status = getattr(function, "status", None)
            compiled_models = field_of(status, "compiled_models")
            if compiled_models is None and callable(getattr(status, "to_dict", None)):
                compiled_models = field_of(status.to_dict(), "compiled_models")
            entry = compiled_models.get(run.id) if isinstance(compiled_models, Mapping) else None
            key = field_of(entry, field)
            source = f"function status.compiled_models[{run.id}].{field}"
        if not isinstance(key, str) or not key.strip():
            raise RuntimeError(
                f"TVM {what} run {run.id} named no model: no run output '{output}' and no "
                f"'{field}' in function status.compiled_models[{run.id}]"
            )
        logger.info("TVM %s run %s produced %s (%s)", what, run.id, key.strip(), source)
        return key.strip()

    def _run_labels(self, extra: Mapping[str, str] | None = None) -> list[str]:
        return encode_labels({LABEL_TOOL: TOOL_NAME, **dict(extra or {})})

    # ------------------------------------------------------------------
    # Provisioner
    # ------------------------------------------------------------------

    def prepare(self, model: ModelRef, target: Target) -> PreparedModel:
        """Build once, compile once per architecture; reuse what exists."""
        if _SO_KEY.match(model.source):
            return PreparedModel(model=model, target=target, reference=model.source, reused=True)
        arch = target.arch
        if not arch:
            raise ValueError(f"digitalhub-tvm compiles for an architecture: give 'arch' to target '{target.profile}'")
        build_key = self._build_key(model)
        compile_key = self._compile_key(model, arch)
        ir_label = f"{LABEL_IR}={build_key}"
        so_label = f"{LABEL_SO}={compile_key}"
        info: dict[str, Any] = {"project": self.project, "arch": arch, "build_key": build_key, "compile_key": compile_key}

        compiled = self._find_model("tvm-so", so_label)
        if compiled is not None:
            logger.info("Reusing compiled model %s for %s on %s", compiled.key, model.name, arch)
            return PreparedModel(model=model, target=target, reference=compiled.key, reused=True, info=info)

        function = self._function_for(model)
        info["function"] = function.key

        ir = self._find_model("tvm-ir", ir_label)
        if ir is not None:
            ir_key = ir.key
            logger.info("Reusing IR model %s for %s", ir_key, model.name)
        else:
            resources, options = self._split(self.build)
            logger.info("TVM build of %s", model.name)
            run = function.run(
                "build",
                wait=False,
                log_info=False,
                labels=self._run_labels(),
                **({"resources": resources} if resources else {}),
                **options,
            )
            wait_for_completion(run, "tvm+build", self.build_timeout_s)
            info["build_run"] = run.id
            ir_key = self._produced_model(function, run, "ir_module", "ir_model", "build")
            self._label_model(ir_key, ir_label)
        info["ir_model"] = ir_key

        resources, options = self._split(self._compile_settings(arch))
        options.setdefault("tag", arch)
        logger.info("TVM compile of %s for %s", model.name, arch)
        run = function.run(
            "compile",
            wait=False,
            log_info=False,
            labels=self._run_labels(),
            ir_model_path=ir_key,
            target_architecture=arch,
            **({"resources": resources} if resources else {}),
            **options,
        )
        wait_for_completion(run, f"tvm+compile ({arch})", self.compile_timeout_s)
        so_key = self._produced_model(function, run, "compiled_so", "compiled_so", "compile")
        info["compile_run"] = run.id
        self._label_model(so_key, so_label)
        return PreparedModel(model=model, target=target, reference=so_key, reused=False, info=info)

    @contextmanager
    def deploy(self, prepared: PreparedModel, target: Target, *, labels: Mapping[str, str]) -> Iterator[Deployment]:
        """Start ``tvm+serve`` on the target profile; stop it on exit."""
        model = prepared.model
        served_name = str(model.options.get("served_name") or model.name)
        if not _SERVED_NAME.match(served_name):
            raise ValueError(f"'{served_name}' is not a valid served name for tvm+serve; set served_name")
        function = self._function_for(model)
        resources, options = self._split(self.serve)
        if target.resources:
            resources = {**(resources or {}), **dict(target.resources)}
        if target.arch:
            options.setdefault("target_architecture", target.arch)

        logger.info("Starting tvm+serve of %s on profile %s", served_name, target.profile)
        run = function.run(
            "serve",
            wait=False,
            log_info=False,
            labels=self._run_labels(labels),
            profile=target.profile,
            served_name=served_name,
            so_model_path=prepared.reference,
            **({"resources": resources} if resources else {}),
            **options,
        )
        with self._lock:
            self._active.add(run.id)
        try:
            service = wait_for_service(run, f"tvm+serve ({target.profile})", self.deploy_timeout_s)
            service_url = str(service["url"])
            with self.access.open(
                project=self.project, run_id=run.id, service_url=service_url, protocol=self.protocol
            ) as endpoint:
                yield Deployment(
                    endpoint=endpoint,
                    protocol=self.protocol,
                    model_name=served_name,
                    target=target,
                    provider="digitalhub",
                    handle={
                        "project": self.project,
                        "run_id": str(run.id),
                        "function": str(function.key),
                        "so_model": prepared.reference,
                        "service_url": service_url,
                        **self.access.describe(),
                    },
                )
        finally:
            try:
                stop_run(run)
                logger.info("Stopped tvm+serve run %s", run.id)
            except Exception as exc:  # noqa: BLE001 - the sweep is the second line of defence
                logger.error("Could not stop serve run %s; a sweep of the campaign will retry: %s", run.id, exc)
            with self._lock:
                self._active.discard(run.id)

    def metrics_manager(self, deployment: Deployment) -> MetricsManager | None:
        """``dhcore`` by default: Core resource metrics of the serve run of the case."""
        if not self.metrics_manager_name:
            return None
        from task_benchmark.core.registry import create

        return create("metrics_manager", self.metrics_manager_name, deployment=deployment, **self.metrics_options)

    def sweep(self, campaign: str) -> Sequence[Mapping[str, str]]:
        """Stop the serve runs of ``campaign`` that no running case owns."""
        with self._lock:
            owned = set(self._active)
        return sweep_serve_runs(
            self.project, SERVE_RUN_KIND, {LABEL_TOOL: TOOL_NAME, LABEL_CAMPAIGN: campaign}, owned=owned
        )
