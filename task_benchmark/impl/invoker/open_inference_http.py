# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Open Inference Protocol v2 over HTTP (roadmap M1.3)."""

from __future__ import annotations

import http.client
import json
from collections.abc import Mapping
from typing import Any, ClassVar
from urllib.parse import quote, urlsplit

import numpy as np

from task_benchmark.core.deployment import Deployment
from task_benchmark.core.invoker import InferRequest, ModelMetadata, Transport, wait_until_ready
from task_benchmark.impl.invoker.oip import BytesEncoding, decode_outputs, encode_inputs, metadata_from_dict


class OpenInferenceError(RuntimeError):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status


class OpenInferenceHttpTransport(Transport):
    """JSON Open Inference requests over one kept-alive HTTP connection.

    Options: ``timeout`` in seconds, ``token`` for a bearer authorization
    header, ``headers``, and ``bytes_encoding`` for ``BYTES`` tensors in JSON
    (``base64`` by default, or ``utf-8``). The binary tensor extension is not
    used yet.
    """

    protocols: ClassVar[frozenset[str]] = frozenset({"http"})

    def __init__(
        self,
        *,
        deployment: Deployment,
        timeout: float = 60.0,
        token: str | None = None,
        headers: Mapping[str, str] | None = None,
        bytes_encoding: BytesEncoding = "base64",
        **options: Any,
    ) -> None:
        endpoint = deployment.endpoint if "://" in deployment.endpoint else f"http://{deployment.endpoint}"
        parts = urlsplit(endpoint)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"Not an HTTP endpoint: {deployment.endpoint}")
        self.scheme = parts.scheme
        self.host = parts.hostname
        self.port = parts.port
        self.prefix = parts.path.rstrip("/")
        self.model = quote(deployment.model_name, safe="")
        self.timeout = float(timeout)
        self.bytes_encoding = bytes_encoding
        self.headers = {"Content-Type": "application/json", "Accept": "application/json", **dict(headers or {})}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        self.connections_opened = 0
        self._connection: http.client.HTTPConnection | None = None

    # ------------------------------------------------------------------

    def _connect(self) -> http.client.HTTPConnection:
        if self._connection is None:
            factory = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
            self._connection = factory(self.host, self.port, timeout=self.timeout)
            self.connections_opened += 1
        return self._connection

    def _request(self, method: str, path: str, body: bytes | None = None) -> tuple[int, bytes]:
        for attempt in (0, 1):
            connection = self._connect()
            try:
                connection.request(method, f"{self.prefix}{path}", body=body, headers=self.headers)
                response = connection.getresponse()
                return response.status, response.read()
            except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError):
                # A kept-alive connection closed by the server: reconnect once.
                self.close()
                if attempt:
                    raise
        raise AssertionError("unreachable")

    def _json(self, method: str, path: str, payload: Any = None) -> Any:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        status, data = self._request(method, path, body)
        if status >= 400:
            raise OpenInferenceError(status, data.decode("utf-8", errors="replace"))
        return json.loads(data) if data else None

    # ------------------------------------------------------------------

    def ready(self, timeout: float) -> ModelMetadata:
        def probe() -> ModelMetadata:
            status, body = self._request("GET", f"/v2/models/{self.model}/ready")
            # A server without the readiness route (404) is ready once it serves metadata.
            if status >= 400 and status != 404:
                raise OpenInferenceError(status, body.decode("utf-8", errors="replace"))
            return metadata_from_dict(self._json("GET", f"/v2/models/{self.model}"))

        return wait_until_ready(probe, timeout)

    def infer(self, request: InferRequest) -> Mapping[str, np.ndarray]:
        payload: dict[str, Any] = {"inputs": encode_inputs(request.inputs, bytes_encoding=self.bytes_encoding)}
        if request.parameters:
            payload["parameters"] = dict(request.parameters)
        response = self._json("POST", f"/v2/models/{self.model}/infer", payload)
        return decode_outputs(response.get("outputs", []))

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None
