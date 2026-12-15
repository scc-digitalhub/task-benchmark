# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Shared parts of the DigitalHub provisioners (design section 10.3).

- Run helpers on top of the DigitalHub SDK: state, failure, labels, stop.
- Endpoint access strategies: ``direct``, ``port-forward``, ``host-rewrite``
  and ``in-cluster``. A strategy turns the service of a serve run into an
  endpoint the driver can reach, and keeps whatever that needs (a
  ``dhcli port-forward`` process) alive until the deployment ends.

The SDK is imported when it is used, so this module loads without the
``digitalhub`` extra.
"""

from __future__ import annotations

import logging
import os
import shutil
import socket
import subprocess
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

#: Run states after which a run does nothing more.
TERMINAL_STATES = frozenset({"COMPLETED", "ERROR", "STOPPED", "CANCELLED", "DELETED", "RUN_ERROR", "FSM_ERROR"})
#: Run states of a failure.
FAILED_STATES = frozenset({"ERROR", "RUN_ERROR", "FSM_ERROR"})

Access = Literal["direct", "port-forward", "host-rewrite", "in-cluster"]
ACCESS_MODES: tuple[str, ...] = ("direct", "port-forward", "host-rewrite", "in-cluster")


def sdk() -> Any:
    """The DigitalHub SDK module; credentials come from its configuration (section 10.4)."""
    try:
        import digitalhub
    except ImportError as exc:  # pragma: no cover - depends on the installed extras
        raise ImportError("The DigitalHub provisioners need the 'digitalhub' extra") from exc
    return digitalhub


# ----------------------------------------------------------------------
# Runs
# ----------------------------------------------------------------------


def field_of(data: Any, key: str) -> Any:
    """``data[key]`` for a mapping, ``data.key`` for an object, else None."""
    if isinstance(data, Mapping):
        return data.get(key)
    return getattr(data, key, None)


def run_state(run: Any) -> str:
    state = field_of(getattr(run, "status", None), "state")
    state = getattr(state, "value", state)
    return str(state or "UNKNOWN").upper()


def run_failure(run: Any, what: str) -> RuntimeError:
    status = getattr(run, "status", None)
    message = field_of(status, "message")
    detail = f": {message}" if message else ""
    return RuntimeError(f"DigitalHub {what} run {getattr(run, 'id', '?')} ended in state {run_state(run)}{detail}")


def run_outputs(run: Any) -> Mapping[str, Any]:
    status = getattr(run, "status", None)
    to_dict = getattr(status, "to_dict", None)
    data = to_dict() if callable(to_dict) else status
    outputs = field_of(data, "outputs")
    return outputs if isinstance(outputs, Mapping) else {}


def run_service(run: Any) -> Mapping[str, Any] | None:
    service = field_of(getattr(run, "status", None), "service")
    return service if isinstance(service, Mapping) else None


def wait_for_completion(run: Any, what: str, timeout: float | None) -> Any:
    """Wait until a job run (build, compile) ends; raise unless it completed."""
    run.wait(log_info=False, timeout=timeout)
    if run_state(run) != "COMPLETED":
        raise run_failure(run, what)
    return run


def wait_for_service(run: Any, what: str, timeout: float | None) -> Mapping[str, Any]:
    """Wait until Core publishes the service of a serve run, and return it.

    The SDK's ``wait`` returns when the service is published or the run
    ended; a run that ended is a failure.
    """
    run.wait(log_info=False, timeout=timeout)
    service = run_service(run)
    state = run_state(run)
    if state in TERMINAL_STATES or service is None:
        raise run_failure(run, what)
    if not service.get("url"):
        raise RuntimeError(f"DigitalHub {what} run {run.id} published a service without a URL: {dict(service)}")
    return service


def stop_run(run: Any) -> None:
    """Stop a run that is still active; a run already ended is left alone."""
    try:
        run.refresh()
    except Exception:  # noqa: BLE001 - stop anyway
        pass
    if run_state(run) in TERMINAL_STATES:
        return
    run.stop()


def encode_labels(labels: Mapping[str, str]) -> list[str]:
    """DigitalHub labels are strings: ``key=value``."""
    return [f"{key}={value}" for key, value in labels.items()]


def decode_labels(values: Sequence[str] | None) -> dict[str, str]:
    decoded: dict[str, str] = {}
    for value in values or ():
        key, sep, rest = str(value).partition("=")
        if sep:
            decoded[key] = rest
    return decoded


def run_labels(run: Any) -> dict[str, str]:
    return decode_labels(field_of(getattr(run, "metadata", None), "labels"))


def sweep_serve_runs(project: str, kind: str, selector: Mapping[str, str], *, owned: set[str]) -> list[dict[str, str]]:
    """Stop the active serve runs of ``kind`` whose labels include ``selector``.

    Runs listed in ``owned`` belong to a case still running and are kept.
    Returns the labels of the stopped runs, with the run identifier.
    """
    stopped: list[dict[str, str]] = []
    for run in sdk().list_runs(project=project, kind=kind):
        labels = run_labels(run)
        if any(labels.get(key) != value for key, value in selector.items()):
            continue
        if run.id in owned or run_state(run) in TERMINAL_STATES:
            continue
        logger.info("Sweep: stopping serve run %s of case %s", run.id, labels.get("task-benchmark/case"))
        try:
            run.stop()
        except Exception as exc:  # noqa: BLE001 - keep sweeping
            logger.warning("Sweep: could not stop run %s: %s", run.id, exc)
            continue
        stopped.append({**labels, "run_id": str(run.id)})
    return stopped


# ----------------------------------------------------------------------
# Endpoint access
# ----------------------------------------------------------------------


def split_host_port(url: str) -> tuple[str, str, int | None, str]:
    """Scheme, host, port and path of a service URL, which may lack a scheme."""
    parts = urlsplit(url if "://" in url else f"http://{url}")
    if not parts.hostname:
        raise ValueError(f"Not a service URL: {url}")
    return parts.scheme, parts.hostname, parts.port, parts.path.rstrip("/")


def endpoint_url(scheme: str, host: str, port: int | None, path: str = "") -> str:
    netloc = f"{host}:{port}" if port is not None else host
    if scheme in ("grpc", "grpcs"):
        return f"{scheme}://{netloc}"
    return f"{scheme}://{netloc}{path}"


def rewrite_host(host: str, *, domain: str | None, cluster_domain: str | None) -> str:
    """Replace the cluster domain of ``host`` with ``domain``, or append it.

    ``svc.digitalhub`` with domain ``ipcei-testbed.internal`` becomes
    ``svc.digitalhub.ipcei-testbed.internal``; with cluster domain
    ``digitalhub`` it becomes ``svc.ipcei-testbed.internal``.
    """
    if not domain:
        raise ValueError("access 'host-rewrite' needs a 'domain'")
    domain = domain.strip(".")
    if cluster_domain:
        suffix = "." + cluster_domain.strip(".")
        if not host.endswith(suffix):
            raise ValueError(f"Service host '{host}' does not end with the cluster domain '{cluster_domain}'")
        host = host[: -len(suffix)]
    return f"{host}.{domain}"


def wait_for_port(host: str, port: int, timeout: float, *, alive: Any = None, interval: float = 0.25) -> None:
    """Wait until a TCP connection to ``host:port`` succeeds.

    ``alive`` is called between attempts and may raise, for example when the
    port-forward process has exited.
    """
    deadline = time.monotonic() + timeout
    last: Exception | None = None
    while True:
        if alive is not None:
            alive()
        try:
            with socket.create_connection((host, port), timeout=min(2.0, max(timeout, 0.1))):
                return
        except OSError as exc:
            last = exc
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{host}:{port} did not accept connections within {timeout:g}s: {last}") from last
        time.sleep(interval)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def find_dhcli(path: str | None = None) -> str:
    """The ``dhcli`` executable: ``path``, ``DHCLI_PATH``, ``DHCLI_HOME`` or the PATH."""
    candidates: list[Path] = []
    for value in (path, os.getenv("DHCLI_PATH")):
        if value:
            candidates.append(Path(value))
    home = os.getenv("DHCLI_HOME")
    if home:
        candidates.append(Path(home))
    found = shutil.which("dhcli")
    if found:
        candidates.append(Path(found))
    for candidate in candidates:
        if candidate.is_dir():
            for name in ("dhcli.exe", "dhcli"):
                if (candidate / name).is_file():
                    return str(candidate / name)
        elif candidate.is_file():
            return str(candidate)
    raise FileNotFoundError("dhcli not found: set the 'dhcli' option, DHCLI_PATH or DHCLI_HOME, or add it to the PATH")


@contextmanager
def port_forward(
    project: str,
    run_id: str,
    local_port: int,
    *,
    dhcli: str | None = None,
    extra_args: Sequence[str] = (),
    timeout: float = 60.0,
    popen: Any = subprocess.Popen,
) -> Iterator[None]:
    """Run ``dhcli port-forward -p <project> <run_id> -l <port>`` while the block runs.

    Waits until the local port accepts connections; fails early, with the
    output of ``dhcli``, when the process exits.
    """
    command = [find_dhcli(dhcli), "port-forward", "-p", project, run_id, "-l", str(local_port), *extra_args]
    logger.info("Port-forward of run %s (project %s) on localhost:%d", run_id, project, local_port)
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as output:
        process = popen(command, stdout=output, stderr=subprocess.STDOUT, text=True)

        def alive() -> None:
            code = process.poll()
            if code is not None:
                output.flush()
                output.seek(0)
                details = output.read().strip()
                raise RuntimeError(f"dhcli port-forward exited with code {code}" + (f": {details}" if details else ""))

        try:
            wait_for_port("127.0.0.1", local_port, timeout, alive=alive)
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


class EndpointAccess:
    """How the driver reaches the service of a serve run (design section 10.3).

    Options, from the runtime entry of the spec:

    - ``access``: ``direct`` (the service URL as published), ``port-forward``
      (a ``dhcli port-forward`` process for the case; the default),
      ``host-rewrite`` (the service host under another ``domain``) or
      ``in-cluster`` (the driver runs in the platform);
    - ``local_port``: the port of the forward; 0, the default, picks a free one;
    - ``dhcli``: path of the executable; ``port_forward_args``: extra arguments;
    - ``domain`` and ``cluster_domain``: for ``host-rewrite``;
    - ``scheme``: ``http`` or ``https`` for HTTP endpoints;
    - ``grpc_port``: the port of the gRPC endpoint of the service, for the
      ``grpc`` protocol; by default the port of the service URL.
    """

    def __init__(
        self,
        *,
        access: Access = "port-forward",
        local_port: int = 0,
        dhcli: str | None = None,
        port_forward_args: Sequence[str] = (),
        domain: str | None = None,
        cluster_domain: str | None = None,
        scheme: str = "http",
        grpc_port: int | None = None,
        connect_timeout_s: float = 60.0,
    ) -> None:
        if access not in ACCESS_MODES:
            raise ValueError(f"Unknown access '{access}'. Use one of: {', '.join(ACCESS_MODES)}")
        if access == "host-rewrite" and not domain:
            raise ValueError("access 'host-rewrite' needs a 'domain'")
        if not 0 <= int(local_port) <= 65535:
            raise ValueError("local_port must be between 0 and 65535")
        self.access = access
        self.local_port = int(local_port)
        self.dhcli = dhcli
        self.port_forward_args = tuple(port_forward_args)
        self.domain = domain
        self.cluster_domain = cluster_domain
        self.scheme = scheme
        self.grpc_port = grpc_port
        self.connect_timeout_s = float(connect_timeout_s)

    @contextmanager
    def open(self, *, project: str, run_id: str, service_url: str, protocol: str) -> Iterator[str]:
        """Yield the endpoint for ``protocol`` and keep it open until the block ends."""
        _, host, port, path = split_host_port(service_url)
        scheme = ("grpcs" if self.scheme == "https" else "grpc") if protocol == "grpc" else self.scheme
        if protocol == "grpc" and self.grpc_port is not None:
            port = int(self.grpc_port)
        if self.access == "port-forward":
            local_port = self.local_port or free_port()
            with port_forward(
                project,
                run_id,
                local_port,
                dhcli=self.dhcli,
                extra_args=self.port_forward_args,
                timeout=self.connect_timeout_s,
            ):
                yield endpoint_url(scheme, "localhost", local_port, path)
            return
        if self.access == "host-rewrite":
            host = rewrite_host(host, domain=self.domain, cluster_domain=self.cluster_domain)
        yield endpoint_url(scheme, host, port, path)

    def describe(self) -> dict[str, str]:
        """What the deployment handle records about the access path."""
        data = {"access": self.access}
        if self.access == "host-rewrite" and self.domain:
            data["domain"] = self.domain
        return data
