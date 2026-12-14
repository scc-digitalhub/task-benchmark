# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Transport to a ``task-inference`` task loaded in process."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from task_benchmark.core.deployment import Deployment
from task_benchmark.core.invoker import InferRequest, ModelMetadata, Transport
from task_benchmark.impl.invoker.oip import decode_outputs, encode_inputs, metadata_from_dict


class LocalTaskInferenceTransport(Transport):
    """Calls a ``task_inference`` task object, the ``resource`` of a local deployment.

    Requests and responses go through the same Open Inference envelope a
    remote service would receive, so the adapter is the same in both cases.
    The request time therefore includes the task's own decoding and
    preprocessing, as it would on a server.
    """

    protocols: ClassVar[frozenset[str]] = frozenset({"local"})

    def __init__(self, *, deployment: Deployment, timeout: float | None = None, **options: Any) -> None:
        if deployment.resource is None:
            raise ValueError("A local deployment must carry the loaded task as its resource")
        self.deployment = deployment
        self.task = deployment.resource
        self.options = dict(options)

    def ready(self, timeout: float) -> ModelMetadata:
        get_metadata = getattr(self.task, "get_metadata", None)
        if get_metadata is None:
            return ModelMetadata(name=self.deployment.model_name)
        metadata = get_metadata(model_name=self.deployment.model_name)
        data = metadata.model_dump() if hasattr(metadata, "model_dump") else dict(metadata)
        return metadata_from_dict(data)

    def infer(self, request: InferRequest) -> Mapping[str, np.ndarray]:
        from task_inference.protocol.v2 import InferenceRequest

        inference_request = InferenceRequest.model_validate(
            {"inputs": encode_inputs(request.inputs, bytes_encoding="raw"), "parameters": dict(request.parameters)}
        )
        response = self.task(inference_request)
        return decode_outputs([output.model_dump(mode="python") for output in response.outputs])

    def close(self) -> None:
        self.task = None
