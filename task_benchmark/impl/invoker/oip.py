# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Conversion between NumPy tensor maps and Open Inference Protocol v2 JSON."""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np

from task_benchmark.core.invoker import ModelMetadata, ParameterSpec, TensorSpec

_NUMPY_TO_OIP = {
    np.dtype("bool"): "BOOL",
    np.dtype("uint8"): "UINT8",
    np.dtype("uint16"): "UINT16",
    np.dtype("uint32"): "UINT32",
    np.dtype("uint64"): "UINT64",
    np.dtype("int8"): "INT8",
    np.dtype("int16"): "INT16",
    np.dtype("int32"): "INT32",
    np.dtype("int64"): "INT64",
    np.dtype("float16"): "FP16",
    np.dtype("float32"): "FP32",
    np.dtype("float64"): "FP64",
}
_OIP_TO_NUMPY = {v: k for k, v in _NUMPY_TO_OIP.items()}

BytesEncoding = Literal["raw", "base64", "utf-8"]


def datatype_of(array: np.ndarray) -> str:
    if array.dtype == object or array.dtype.kind in ("S", "U"):
        return "BYTES"
    try:
        return _NUMPY_TO_OIP[np.dtype(array.dtype)]
    except KeyError as exc:
        raise ValueError(f"Unsupported tensor dtype {array.dtype}") from exc


def _encode_bytes(item: Any, encoding: BytesEncoding) -> Any:
    if isinstance(item, (bytes, bytearray)):
        if encoding == "base64":
            return base64.b64encode(bytes(item)).decode("ascii")
        if encoding == "utf-8":
            return bytes(item).decode("utf-8")
        return bytes(item)
    return item


def encode_inputs(arrays: Mapping[str, np.ndarray], *, bytes_encoding: BytesEncoding = "raw") -> list[dict[str, Any]]:
    """Tensor map to OIP request inputs; data in row-major order."""
    inputs = []
    for name, array in arrays.items():
        array = np.asarray(array)
        datatype = datatype_of(array)
        if datatype == "BYTES":
            data = [_encode_bytes(item, bytes_encoding) for item in array.ravel().tolist()]
        else:
            data = array.ravel().tolist()
        inputs.append({"name": name, "shape": list(array.shape), "datatype": datatype, "data": data})
    return inputs


def output_to_array(output: Mapping[str, Any]) -> np.ndarray:
    """One OIP output tensor to a NumPy array; ``BYTES`` give an object array."""
    datatype = str(getattr(output["datatype"], "value", output["datatype"]))
    shape = [int(d) for d in output.get("shape", [])]
    data = output.get("data")
    if data is None:
        raise ValueError(f"Output '{output.get('name')}' has no data")
    if datatype == "BYTES":
        flat = list(_flatten(data))
        array = np.empty(len(flat), dtype=object)
        array[:] = flat
    else:
        array = np.asarray(list(_flatten(data)), dtype=_OIP_TO_NUMPY[datatype])
    return array.reshape(shape) if shape else array


def _flatten(data: Any) -> Any:
    if isinstance(data, (list, tuple)):
        for item in data:
            yield from _flatten(item)
    else:
        yield data


def decode_outputs(outputs: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    return {output["name"]: output_to_array(output) for output in outputs}


def metadata_from_dict(data: Mapping[str, Any]) -> ModelMetadata:
    """Model metadata (``GET v2/models/<name>``) to :class:`ModelMetadata`."""

    def tensors(key: str) -> tuple[TensorSpec, ...]:
        return tuple(
            TensorSpec(name=t["name"], datatype=str(t["datatype"]), shape=tuple(int(d) for d in t.get("shape", [])))
            for t in data.get(key) or []
        )

    parameters = data.get("parameters")
    return ModelMetadata(
        name=str(data.get("name", "")),
        inputs=tensors("inputs"),
        outputs=tensors("outputs"),
        parameters=(
            tuple(
                ParameterSpec(
                    name=p["name"],
                    datatype=str(p.get("datatype", "")),
                    required=bool(p.get("required", False)),
                    default=p.get("default"),
                )
                for p in parameters
            )
            if isinstance(parameters, list)
            else None
        ),
        platform=str(data.get("platform") or ""),
        versions=tuple(data.get("versions") or ()),
    )
