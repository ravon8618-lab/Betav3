"""Custom quant_router handlers for MiniMax-H3 checkpoints (W6A8 INT8, ConvRot W4A4, and comfy_quant W4A8)."""
from __future__ import annotations

import ast
import json
import os
import sys
import types
import torch
from torch.utils import _pytree as pytree
from optimum.quanto import QModuleMixin
from optimum.quanto.tensor.qtensor import QTensor
from optimum.quanto.tensor.qtype import qtype as _quanto_qtype, qtypes as _quanto_qtypes

_FUSED_SPLIT_MARKER_SUFFIX = ".qweight"

try:
    from torch._subclasses.fake_tensor import is_fake as _torch_is_fake_tensor
except Exception:  # pragma: no cover
    _torch_is_fake_tensor = None


def _is_fake_tensor(tensor):
    return bool(torch.is_tensor(tensor) and _torch_is_fake_tensor is not None and _torch_is_fake_tensor(tensor))


def _is_tensor_like(value):
    return value is not None and hasattr(value, "dtype") and hasattr(value, "shape") and hasattr(value, "ndim")


def _decode_quant_metadata(metadata):
    if not isinstance(metadata, dict):
        return {}
    value = metadata.get("_quantization_metadata", {})
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value.get("layers", {}) if isinstance(value, dict) else {}


def _decode_comfy_quant_tensor(tensor):
    if not _is_tensor_like(tensor) or getattr(tensor, "dtype", None) != torch.uint8:
        return {}
    try:
        n = int(tensor.numel())
    except Exception:
        return {}
    if n <= 0 or n > 4096:
        return {}
    try:
        raw = bytes(tensor.detach().cpu().tolist()).decode("utf-8")
    except Exception:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        try:
            parsed = ast.literal_eval(raw)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}


def _find_layer_config(layers, base, state_dict=None):
    config = layers.get(base) if layers else None
    if not config and layers:
        config = next((v for name, v in layers.items() if base.endswith(name) or name.endswith(base)), None)
    if isinstance(config, dict) and config:
        return config
    if state_dict is not None:
        cq = state_dict.get(base + ".comfy_quant")
        parsed = _decode_comfy_quant_tensor(cq)
        if parsed:
            return parsed
    return {}


def _workspace_rows(k: int, n: int) -> int:
    workspace_mb = max(1, int(os.environ.get("WAN2GP_W4A8_WORKSPACE_MB", "64")))
    max_rows = max(256, int(os.environ.get("WAN2GP_W4A8_WORKSPACE_ROWS", "2048")))
    rows = max(256, workspace_mb * 1024 * 1024 // max(1, k))
    rows = max(256, rows // 256 * 256)
    return min(n, rows, max_rows)


def _kernel_backend(device):
    if device.type != "cuda" or torch.version.cuda is None:
        return None
    try:
        from shared.kernels import quanto_int8_triton
        with torch.cuda.device(device):
            return quanto_int8_triton if quanto_int8_triton.is_available(device) else None
    except Exception:
        return None


def _portable_int_mm(a_int8: torch.Tensor, b_int8: torch.Tensor) -> torch.Tensor:
    rows, k = a_int8.shape
    if a_int8.device.type == "cpu" or (a_int8.device.type == "cuda" and rows > 16 and k % 16 == 0 and b_int8.shape[0] % 16 == 0):
        try:
            return torch._int_mm(a_int8, b_int8.t())
        except RuntimeError:
            pass
    return torch.nn.functional.linear(a_int8.to(torch.float32), b_int8.to(torch.float32))


def _quantize_activation(input_2d: torch.Tensor):
    scale = input_2d.abs().amax(dim=-1, keepdim=True).float().div_(127).clamp_(min=1e-30)
    quantized = input_2d.div(scale.to(input_2d.dtype)).round_().clamp_(-128, 127).to(torch.int8)
    return quantized, scale.reshape(-1)


def _rotate_activation(input_t: torch.Tensor, group_size: int) -> torch.Tensor:
    from shared.qtypes.int8_convrot import _rotate_activation as _w2g_rotate
    return _w2g_rotate(input_t, group_size)


# ============================================================================
# 1. W6A8 INT8 (6-bit bit-packed codes + per-group FP8 scale + s_channel)
# ============================================================================
_W6A8_QTYPE_NAME = "w6a8_int8"
if _W6A8_QTYPE_NAME not in _quanto_qtypes:
    _quanto_qtypes[_W6A8_QTYPE_NAME] = _quanto_qtype(
        _W6A8_QTYPE_NAME,
        is_floating_point=False,
        bits=6,
        dtype=torch.int8,
        qmin=-31,
        qmax=31,
    )
_W6A8_QTYPE = _quanto_qtypes[_W6A8_QTYPE_NAME]


def _decode_w6a8_torch(qdata: torch.Tensor, s_rel: torch.Tensor, group_size: int) -> torch.Tensor:
    n, packed_k = qdata.shape
    k = (packed_k * 4) // 3
    groups = k // group_size
    packed = qdata.view(torch.uint8).to(torch.int32)
    low_bytes = packed[:, : k // 2]
    lo4 = torch.stack((low_bytes & 0x0F, (low_bytes >> 4) & 0x0F), dim=-1).reshape(n, k)
    hi_bytes = packed[:, k // 2 :]
    hi2 = torch.stack(
        (hi_bytes & 0x03, (hi_bytes >> 2) & 0x03, (hi_bytes >> 4) & 0x03, (hi_bytes >> 6) & 0x03),
        dim=-1,
    ).reshape(n, k)
    codes = lo4 | (hi2 << 4)
    if s_rel.dtype == torch.uint8 and hasattr(torch, "float8_e4m3fn"):
        s_rel = s_rel.view(torch.float8_e4m3fn)
    values = (codes.float() - 32.0).view(n, groups, group_size) * s_rel.float().unsqueeze(-1)
    return values.view(n, k).round_().clamp_(-127, 127).to(torch.int8)


def _prepare_w6a8_input(input_t: torch.Tensor, weight):
    x2d = input_t.reshape(-1, input_t.shape[-1])
    rows, k = x2d.shape
    activation = torch.empty((rows, k), dtype=torch.int8, device=x2d.device)
    activation_scale = torch.empty(rows, dtype=torch.float32, device=x2d.device)
    tile_rows = max(1, (1 << 24) // max(1, k))
    for start in range(0, rows, tile_rows):
        end = min(start + tile_rows, rows)
        rotated = _rotate_activation(x2d[start:end], weight._convrot_group_size)
        quantized, scale = _quantize_activation(rotated)
        activation[start:end].copy_(quantized)
        activation_scale[start:end].copy_(scale)
        del rotated, quantized, scale
    return activation, activation_scale, x2d.dtype


def _w6a8_rows(prepared, weight, bias, first: int, last: int) -> torch.Tensor:
    activation, activation_scale, dtype = prepared
    rows, k = activation.shape
    chunk_rows = _workspace_rows(k, last - first)
    output = torch.empty((rows, last - first), dtype=dtype, device=activation.device)
    backend = _kernel_backend(activation.device)
    for start in range(first, last, chunk_rows):
        end = min(start + chunk_rows, last)
        tile = output[:, start - first : end - first]
        decoded = _decode_w6a8_torch(weight._data[start:end], weight._s_rel[start:end], weight._group_size)
        s_chan = weight._s_channel[start:end].float()
        if backend is not None:
            backend.scaled_int8_mm(activation, decoded, activation_scale, s_chan, out_dtype=dtype, out=tile)
        else:
            accum = _portable_int_mm(activation, decoded)
            tile.copy_((accum.float() * activation_scale.float().unsqueeze(1) * s_chan.unsqueeze(0)).to(dtype))
        if bias is not None:
            tile.add_(bias[start:end].to(device=activation.device, dtype=dtype))
        del decoded
    return output


def _w6a8_linear(input_t: torch.Tensor, weight, bias=None) -> torch.Tensor:
    if _is_fake_tensor(input_t):
        return input_t.new_empty((*input_t.shape[:-1], weight.shape[0]))
    prepared = _prepare_w6a8_input(input_t, weight)
    return _w6a8_rows(prepared, weight, bias, 0, weight.shape[0]).reshape(*input_t.shape[:-1], weight.shape[0])


class W6A8Int8WeightTensor(QTensor):
    @staticmethod
    def create(weight_packed, s_rel, s_channel, size, stride, dtype, group_size, convrot_group_size, qtype=_W6A8_QTYPE, axis=0, requires_grad=False):
        return W6A8Int8WeightTensor(
            qtype, axis, size, stride, weight_packed, s_rel, s_channel, dtype, group_size, convrot_group_size, requires_grad
        )

    @staticmethod
    def __new__(cls, qtype, axis, size, stride, weight_packed, s_rel, s_channel, dtype, group_size, convrot_group_size, requires_grad=False):
        return torch.Tensor._make_wrapper_subclass(
            cls, size, strides=stride, dtype=dtype, device=weight_packed.device, requires_grad=requires_grad
        )

    def __init__(self, qtype, axis, size, stride, weight_packed, s_rel, s_channel, dtype, group_size, convrot_group_size, requires_grad=False):
        super().__init__(qtype, axis)
        self._data = weight_packed
        self._s_rel = s_rel
        self._s_channel = s_channel
        self._group_size = int(group_size)
        self._convrot_group_size = int(convrot_group_size)

    def __repr__(self):
        return f"W6A8Int8WeightTensor(shape={tuple(self.shape)}, dtype={self.dtype}, device={self.device})"

    __str__ = __repr__

    def dequantize(self, dtype=None, device=None):
        dtype = self.dtype if dtype is None else dtype
        device = self.device if device is None else torch.device(device)
        packed = self._data if self._data.device == device else self._data.to(device)
        s_rel = self._s_rel if self._s_rel.device == device else self._s_rel.to(device)
        s_chan = self._s_channel if self._s_channel.device == device else self._s_channel.to(device)
        decoded = _decode_w6a8_torch(packed, s_rel, self._group_size).float()
        decoded.mul_(s_chan.float().unsqueeze(1))
        return _rotate_activation(decoded.to(dtype), self._convrot_group_size)

    def get_quantized_subtensors(self):
        return [("weight_packed", self._data), ("s_rel", self._s_rel), ("s_channel", self._s_channel)]

    def set_quantized_subtensors(self, sub_tensors):
        values = dict(sub_tensors)
        self._data = values.get("weight_packed", self._data)
        self._s_rel = values.get("s_rel", self._s_rel)
        self._s_channel = values.get("s_channel", self._s_channel)

    def __tensor_flatten__(self):
        return ["_data", "_s_rel", "_s_channel"], {
            "qtype": self._qtype.name,
            "axis": str(self._axis),
            "size": str(list(self.size())),
            "stride": str(list(self.stride())),
            "dtype": str(self.dtype),
            "group_size": str(self._group_size),
            "convrot_group_size": str(self._convrot_group_size),
        }

    @staticmethod
    def __tensor_unflatten__(inner_tensors, metadata, outer_size, outer_stride):
        dtype = getattr(torch, metadata["dtype"].removeprefix("torch."))
        return W6A8Int8WeightTensor.create(
            inner_tensors["_data"],
            inner_tensors["_s_rel"],
            inner_tensors["_s_channel"],
            ast.literal_eval(metadata["size"]),
            ast.literal_eval(metadata["stride"]),
            dtype,
            int(metadata["group_size"]),
            int(metadata["convrot_group_size"]),
            qtype=_quanto_qtypes[metadata["qtype"]],
            axis=ast.literal_eval(metadata["axis"]),
        )

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.nn.functional.linear:
            inp, weight = args[:2]
            bias = args[2] if len(args) > 2 else kwargs.get("bias")
            if isinstance(weight, W6A8Int8WeightTensor):
                return _w6a8_linear(inp, weight, bias)
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    @classmethod
    def __torch_dispatch__(cls, op, types, args, kwargs=None):
        packet = op.overloadpacket
        kwargs = dict(kwargs or {})
        if packet is torch.ops.aten.detach:
            tensor = args[0]
            fields, metadata = tensor.__tensor_flatten__()
            return cls.__tensor_unflatten__(
                {name: packet(getattr(tensor, name)) for name in fields}, metadata, tensor.size(), tensor.stride()
            )
        if packet in (torch.ops.aten._to_copy, torch.ops.aten.to):
            tensor = args[0]
            dtype = kwargs.pop("dtype", tensor.dtype)
            device = torch.device(kwargs.pop("device", tensor.device))
            if dtype != tensor.dtype:
                raise ValueError("The dtype of a W6A8 weight tensor cannot be changed")
            if tensor.device.type == "cuda" and device.type == "cpu":
                kwargs["non_blocking"] = False
            fields, metadata = tensor.__tensor_flatten__()
            moved = {name: packet(getattr(tensor, name), device=device, **kwargs) for name in fields}
            return cls.__tensor_unflatten__(moved, metadata, tensor.size(), tensor.stride())
        if packet in (torch.ops.aten._pin_memory, torch.ops.aten.alias):
            tensor = args[0]
            fields, metadata = tensor.__tensor_flatten__()
            moved = {name: packet(getattr(tensor, name)) for name in fields}
            return cls.__tensor_unflatten__(moved, metadata, tensor.size(), tensor.stride())
        args, kwargs = pytree.tree_map_only(W6A8Int8WeightTensor, lambda t: t.dequantize(), (args, kwargs or {}))
        return packet(*args, **kwargs)


class QLinearW6A8Int8(QModuleMixin, torch.nn.Linear):
    @classmethod
    def qcreate(cls, module, weights, activations=None, optimizer=None, device=None):
        dtype = module.weight.dtype if torch.is_tensor(module.weight) and module.weight.dtype.is_floating_point else torch.float16
        return cls(
            module.in_features,
            module.out_features,
            module.bias is not None,
            device=device,
            dtype=dtype,
            weights=weights,
            activations=activations,
            optimizer=optimizer,
            quantize_input=True,
        )

    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None, weights=None, activations=None, optimizer=None, quantize_input=True):
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            device=device,
            dtype=dtype,
            weights=weights,
            activations=activations,
            optimizer=optimizer,
            quantize_input=quantize_input,
        )
        self._w6a8_default_dtype = dtype
        self._mm_requires_native_linear_forward = True

    def set_default_dtype(self, dtype):
        self._w6a8_default_dtype = dtype

    @property
    def qweight(self):
        return self.weight if self.weight_qtype == _W6A8_QTYPE else super().qweight

    def forward(self, input_t):
        return _w6a8_linear(input_t, self.qweight, self.bias)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        if self.weight_qtype != _W6A8_QTYPE:
            return super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        names = ("_data", "_s_rel", "_s_channel", "_group_size", "_convrot_group_size")
        values = {name: state_dict.pop(prefix + "weight." + name, None) for name in names}
        for required in names:
            if values[required] is None:
                missing_keys.append(prefix + "weight." + required)
        if all(values[name] is not None for name in names):
            dtype = self._w6a8_default_dtype or self.weight.dtype
            weight = W6A8Int8WeightTensor.create(
                values["_data"],
                values["_s_rel"],
                values["_s_channel"],
                self.weight.size(),
                self.weight.stride(),
                dtype,
                int(values["_group_size"].item()),
                int(values["_convrot_group_size"].item()),
                requires_grad=False,
            )
            self.weight = torch.nn.Parameter(weight, requires_grad=False)
        bias = state_dict.pop(prefix + "bias", None)
        if bias is not None:
            self.bias = torch.nn.Parameter(bias.to(self._w6a8_default_dtype or bias.dtype), requires_grad=False)
        device = values["_data"].device if values["_data"] is not None else self.weight.device
        self.input_scale = state_dict.pop(prefix + "input_scale", torch.ones((), dtype=torch.float32, device=device))
        self.output_scale = state_dict.pop(prefix + "output_scale", torch.ones((), dtype=torch.float32, device=device))
        return


class _W6A8RowProjection:
    @staticmethod
    def supports(module, x):
        weight = getattr(module, "weight", None)
        return isinstance(weight, W6A8Int8WeightTensor) and not _is_fake_tensor(x)

    @staticmethod
    def key(module):
        return "w6a8_int8", module.weight._convrot_group_size

    @staticmethod
    def prepare(module, x):
        return _prepare_w6a8_input(x, module.weight)

    @staticmethod
    def rows(module, prepared, start, stop):
        return _w6a8_rows(prepared, module.weight, module.bias, start, stop)

    @staticmethod
    def slice_input(prepared, start, stop):
        activation, activation_scale, dtype = prepared
        return activation[start:stop], activation_scale[start:stop], dtype


def _collect_w6a8_specs(state_dict, metadata=None):
    layers = _decode_quant_metadata(metadata)
    specs = []
    for key, s_rel in state_dict.items():
        if not key.endswith(".weight_s_rel") or not _is_tensor_like(s_rel) or s_rel.ndim != 2:
            continue
        base = key[: -len(".weight_s_rel")]
        weight = state_dict.get(base + ".weight")
        s_channel = state_dict.get(base + ".weight_s_channel")
        codebook = state_dict.get(base + ".weight_codebook")
        if not _is_tensor_like(weight) or weight.dtype != torch.int8 or weight.ndim != 2:
            continue
        if not _is_tensor_like(s_channel) or s_channel.numel() != weight.shape[0]:
            continue
        if (weight.shape[1] * 4) % 3 != 0:
            continue
        config = _find_layer_config(layers, base, state_dict)
        quant_format = str(config.get("format", "")).lower() if isinstance(config, dict) else ""
        if quant_format and not quant_format.startswith("w6a8"):
            continue
        if not quant_format and codebook is not None:
            continue
        logical_k = (weight.shape[1] * 4) // 3
        if s_rel.shape[0] != weight.shape[0] or s_rel.shape[1] == 0 or logical_k % s_rel.shape[1] != 0:
            continue
        inferred_group_size = logical_k // s_rel.shape[1]
        group_size = int(config.get("group_size", inferred_group_size)) if isinstance(config, dict) else inferred_group_size
        convrot_group_size = int(config.get("convrot_groupsize", 256)) if isinstance(config, dict) else 256
        if group_size != inferred_group_size or logical_k % convrot_group_size != 0:
            continue
        specs.append({
            "name": base,
            "weight": weight,
            "s_rel": s_rel,
            "s_channel": s_channel,
            "group_size": group_size,
            "convrot_group_size": convrot_group_size,
        })
    return specs


class _W6A8HandlerModule:
    HANDLER_NAME = "w6a8_int8"
    HANDLER_PRIORITY = 4
    W6A8_QTYPE = _W6A8_QTYPE
    QLinearW6A8Int8 = QLinearW6A8Int8

    @staticmethod
    def detect(state_dict, verboseLevel=1, metadata=None):
        specs = _collect_w6a8_specs(state_dict, metadata)
        return {
            "matched": bool(specs),
            "kind": "w6a8_int8" if specs else "none",
            "details": {"count": len(specs), "names": [spec["name"] for spec in specs[:8]]},
        }

    @staticmethod
    def convert_to_quanto(state_dict, default_dtype, verboseLevel=1, detection=None, metadata=None):
        if detection is not None and not detection.get("matched", False):
            return {"state_dict": state_dict, "quant_map": {}}
        specs = _collect_w6a8_specs(state_dict, metadata)
        quant_map = {}
        for spec in specs:
            base = spec["name"]
            state_dict[base + ".weight._data"] = state_dict.pop(base + ".weight")
            state_dict[base + ".weight._s_rel"] = state_dict.pop(base + ".weight_s_rel")
            state_dict[base + ".weight._s_channel"] = state_dict.pop(base + ".weight_s_channel")
            state_dict.pop(base + ".comfy_quant", None)
            device = spec["weight"].device
            state_dict[base + ".weight._group_size"] = torch.tensor(spec["group_size"], dtype=torch.int32, device=device)
            state_dict[base + ".weight._convrot_group_size"] = torch.tensor(spec["convrot_group_size"], dtype=torch.int32, device=device)
            state_dict[base + _FUSED_SPLIT_MARKER_SUFFIX] = torch.empty(0, dtype=torch.uint8, device=device)
            state_dict[base + ".input_scale"] = torch.ones((), dtype=torch.float32, device=device)
            state_dict[base + ".output_scale"] = torch.ones((), dtype=torch.float32, device=device)
            qconfig = {"weights": _W6A8_QTYPE_NAME, "activations": "none"}
            quant_map[base] = qconfig
            quant_map[base + ".weight"] = qconfig
        return {"state_dict": state_dict, "quant_map": quant_map}

    @staticmethod
    def split_fused_weights(state_dict, fused_split_map, quantization_map=None, allowed_bases=None, default_dtype=None, verboseLevel=1):
        from mmgp import offload
        state_dict, split_bases = offload.sd_split_linear(
            state_dict,
            fused_split_map,
            split_fields={"weight._data": 0, "weight._s_rel": 0, "weight._s_channel": 0, "bias": 0},
            share_fields=("weight._group_size", "weight._convrot_group_size", "input_scale", "output_scale"),
            verboseLevel=verboseLevel,
            allowed_bases=allowed_bases,
            return_split_bases=True,
        )
        for base in split_bases:
            state_dict.pop(base + _FUSED_SPLIT_MARKER_SUFFIX, None)
        return state_dict, split_bases

    @staticmethod
    def apply_pre_quantization(model, state_dict, quantization_map, default_dtype=None, verboseLevel=1):
        for key in [k for k, v in state_dict.items() if k.endswith(_FUSED_SPLIT_MARKER_SUFFIX) and torch.is_tensor(v) and v.numel() == 0]:
            state_dict.pop(key)
        return quantization_map or {}, []

    @staticmethod
    def detect_quantization_label_from_filename(filename, verboseLevel=0):
        name = os.path.basename(str(filename)).lower() if filename else ""
        return "W6A8 INT8 ConvRot" if "w6a8" in name else ""


# ============================================================================
# 2. ConvRot W4A4 (packed signed int4 [N, K/2] + per-channel weight_scale)
# ============================================================================
_W4A4_QTYPE_NAME = "convrot_w4a4"
if _W4A4_QTYPE_NAME not in _quanto_qtypes:
    _quanto_qtypes[_W4A4_QTYPE_NAME] = _quanto_qtype(
        _W4A4_QTYPE_NAME,
        is_floating_point=False,
        bits=4,
        dtype=torch.int8,
        qmin=-8,
        qmax=7,
    )
_W4A4_QTYPE = _quanto_qtypes[_W4A4_QTYPE_NAME]


def _decode_w4a4_torch(qdata: torch.Tensor) -> torch.Tensor:
    x32 = qdata.to(torch.int32)
    lo = x32 & 0x0F
    hi = (x32 >> 4) & 0x0F
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = torch.where(hi >= 8, hi - 16, hi)
    return torch.stack((lo, hi), dim=-1).reshape(qdata.shape[0], qdata.shape[1] * 2).to(torch.int8)


def _prepare_w4a4_input(input_t: torch.Tensor, weight):
    x2d = input_t.reshape(-1, input_t.shape[-1])
    rows, k = x2d.shape
    activation = torch.empty((rows, k), dtype=torch.int8, device=x2d.device)
    activation_scale = torch.empty(rows, dtype=torch.float32, device=x2d.device)
    tile_rows = max(1, (1 << 24) // max(1, k))
    for start in range(0, rows, tile_rows):
        end = min(start + tile_rows, rows)
        rotated = _rotate_activation(x2d[start:end], weight._convrot_group_size)
        quantized, scale = _quantize_activation(rotated)
        activation[start:end].copy_(quantized)
        activation_scale[start:end].copy_(scale)
        del rotated, quantized, scale
    return activation, activation_scale, x2d.dtype


def _w4a4_rows(prepared, weight, bias, first: int, last: int) -> torch.Tensor:
    activation, activation_scale, dtype = prepared
    rows, k = activation.shape
    chunk_rows = _workspace_rows(k, last - first)
    output = torch.empty((rows, last - first), dtype=dtype, device=activation.device)
    backend = _kernel_backend(activation.device)
    for start in range(first, last, chunk_rows):
        end = min(start + chunk_rows, last)
        tile = output[:, start - first : end - first]
        decoded = _decode_w4a4_torch(weight._data[start:end])
        w_scale = weight._scale.reshape(-1)[start:end].float()
        if backend is not None:
            backend.scaled_int8_mm(activation, decoded, activation_scale, w_scale, out_dtype=dtype, out=tile)
        else:
            accum = _portable_int_mm(activation, decoded)
            tile.copy_((accum.float() * activation_scale.float().unsqueeze(1) * w_scale.unsqueeze(0)).to(dtype))
        if bias is not None:
            tile.add_(bias[start:end].to(device=activation.device, dtype=dtype))
        del decoded
    return output


def _w4a4_linear(input_t: torch.Tensor, weight, bias=None) -> torch.Tensor:
    if _is_fake_tensor(input_t):
        return input_t.new_empty((*input_t.shape[:-1], weight.shape[0]))
    prepared = _prepare_w4a4_input(input_t, weight)
    return _w4a4_rows(prepared, weight, bias, 0, weight.shape[0]).reshape(*input_t.shape[:-1], weight.shape[0])


class ConvRotW4A4WeightTensor(QTensor):
    @staticmethod
    def create(weight_packed, scale, size, stride, dtype, convrot_group_size, qtype=_W4A4_QTYPE, axis=0, requires_grad=False):
        return ConvRotW4A4WeightTensor(qtype, axis, size, stride, weight_packed, scale, dtype, convrot_group_size, requires_grad)

    @staticmethod
    def __new__(cls, qtype, axis, size, stride, weight_packed, scale, dtype, convrot_group_size, requires_grad=False):
        return torch.Tensor._make_wrapper_subclass(
            cls, size, strides=stride, dtype=dtype, device=weight_packed.device, requires_grad=requires_grad
        )

    def __init__(self, qtype, axis, size, stride, weight_packed, scale, dtype, convrot_group_size, requires_grad=False):
        super().__init__(qtype, axis)
        self._data = weight_packed
        self._scale = scale
        self._convrot_group_size = int(convrot_group_size)

    def __repr__(self):
        return f"ConvRotW4A4WeightTensor(shape={tuple(self.shape)}, dtype={self.dtype}, device={self.device})"

    __str__ = __repr__

    def dequantize(self, dtype=None, device=None):
        dtype = self.dtype if dtype is None else dtype
        device = self.device if device is None else torch.device(device)
        packed = self._data if self._data.device == device else self._data.to(device)
        scale = self._scale if self._scale.device == device else self._scale.to(device)
        decoded = _decode_w4a4_torch(packed).float() * scale.float().reshape(-1, 1)
        return _rotate_activation(decoded.to(dtype), self._convrot_group_size)

    def get_quantized_subtensors(self):
        return [("weight_packed", self._data), ("scale", self._scale)]

    def set_quantized_subtensors(self, sub_tensors):
        values = dict(sub_tensors)
        self._data = values.get("weight_packed", self._data)
        self._scale = values.get("scale", self._scale)

    def __tensor_flatten__(self):
        return ["_data", "_scale"], {
            "qtype": self._qtype.name,
            "axis": str(self._axis),
            "size": str(list(self.size())),
            "stride": str(list(self.stride())),
            "dtype": str(self.dtype),
            "convrot_group_size": str(self._convrot_group_size),
        }

    @staticmethod
    def __tensor_unflatten__(inner_tensors, metadata, outer_size, outer_stride):
        dtype = getattr(torch, metadata["dtype"].removeprefix("torch."))
        return ConvRotW4A4WeightTensor.create(
            inner_tensors["_data"],
            inner_tensors["_scale"],
            ast.literal_eval(metadata["size"]),
            ast.literal_eval(metadata["stride"]),
            dtype,
            int(metadata["convrot_group_size"]),
            qtype=_quanto_qtypes[metadata["qtype"]],
            axis=ast.literal_eval(metadata["axis"]),
        )

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.nn.functional.linear:
            inp, weight = args[:2]
            bias = args[2] if len(args) > 2 else kwargs.get("bias")
            if isinstance(weight, ConvRotW4A4WeightTensor):
                return _w4a4_linear(inp, weight, bias)
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    @classmethod
    def __torch_dispatch__(cls, op, types, args, kwargs=None):
        packet = op.overloadpacket
        kwargs = dict(kwargs or {})
        if packet is torch.ops.aten.detach:
            tensor = args[0]
            fields, metadata = tensor.__tensor_flatten__()
            return cls.__tensor_unflatten__(
                {name: packet(getattr(tensor, name)) for name in fields}, metadata, tensor.size(), tensor.stride()
            )
        if packet in (torch.ops.aten._to_copy, torch.ops.aten.to):
            tensor = args[0]
            dtype = kwargs.pop("dtype", tensor.dtype)
            device = torch.device(kwargs.pop("device", tensor.device))
            if dtype != tensor.dtype:
                raise ValueError("The dtype of a ConvRot W4A4 weight tensor cannot be changed")
            if tensor.device.type == "cuda" and device.type == "cpu":
                kwargs["non_blocking"] = False
            fields, metadata = tensor.__tensor_flatten__()
            moved = {name: packet(getattr(tensor, name), device=device, **kwargs) for name in fields}
            return cls.__tensor_unflatten__(moved, metadata, tensor.size(), tensor.stride())
        if packet in (torch.ops.aten._pin_memory, torch.ops.aten.alias):
            tensor = args[0]
            fields, metadata = tensor.__tensor_flatten__()
            moved = {name: packet(getattr(tensor, name)) for name in fields}
            return cls.__tensor_unflatten__(moved, metadata, tensor.size(), tensor.stride())
        args, kwargs = pytree.tree_map_only(ConvRotW4A4WeightTensor, lambda t: t.dequantize(), (args, kwargs or {}))
        return packet(*args, **kwargs)


class QLinearConvRotW4A4(QModuleMixin, torch.nn.Linear):
    @classmethod
    def qcreate(cls, module, weights, activations=None, optimizer=None, device=None):
        dtype = module.weight.dtype if torch.is_tensor(module.weight) and module.weight.dtype.is_floating_point else torch.float16
        return cls(
            module.in_features,
            module.out_features,
            module.bias is not None,
            device=device,
            dtype=dtype,
            weights=weights,
            activations=activations,
            optimizer=optimizer,
            quantize_input=True,
        )

    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None, weights=None, activations=None, optimizer=None, quantize_input=True):
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            device=device,
            dtype=dtype,
            weights=weights,
            activations=activations,
            optimizer=optimizer,
            quantize_input=quantize_input,
        )
        self._w4a4_default_dtype = dtype
        self._mm_requires_native_linear_forward = True

    def set_default_dtype(self, dtype):
        self._w4a4_default_dtype = dtype

    @property
    def qweight(self):
        return self.weight if self.weight_qtype == _W4A4_QTYPE else super().qweight

    def forward(self, input_t):
        return _w4a4_linear(input_t, self.qweight, self.bias)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        if self.weight_qtype != _W4A4_QTYPE:
            return super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        names = ("_data", "_scale", "_convrot_group_size")
        values = {name: state_dict.pop(prefix + "weight." + name, None) for name in names}
        for required in names:
            if values[required] is None:
                missing_keys.append(prefix + "weight." + required)
        if all(values[name] is not None for name in names):
            dtype = self._w4a4_default_dtype or self.weight.dtype
            weight = ConvRotW4A4WeightTensor.create(
                values["_data"],
                values["_scale"],
                self.weight.size(),
                self.weight.stride(),
                dtype,
                int(values["_convrot_group_size"].item()),
                requires_grad=False,
            )
            self.weight = torch.nn.Parameter(weight, requires_grad=False)
        bias = state_dict.pop(prefix + "bias", None)
        if bias is not None:
            self.bias = torch.nn.Parameter(bias.to(self._w4a4_default_dtype or bias.dtype), requires_grad=False)
        device = values["_data"].device if values["_data"] is not None else self.weight.device
        self.input_scale = state_dict.pop(prefix + "input_scale", torch.ones((), dtype=torch.float32, device=device))
        self.output_scale = state_dict.pop(prefix + "output_scale", torch.ones((), dtype=torch.float32, device=device))
        return


class _ConvRotW4A4RowProjection:
    @staticmethod
    def supports(module, x):
        weight = getattr(module, "weight", None)
        return isinstance(weight, ConvRotW4A4WeightTensor) and not _is_fake_tensor(x)

    @staticmethod
    def key(module):
        return "convrot_w4a4", module.weight._convrot_group_size

    @staticmethod
    def prepare(module, x):
        return _prepare_w4a4_input(x, module.weight)

    @staticmethod
    def rows(module, prepared, start, stop):
        return _w4a4_rows(prepared, module.weight, module.bias, start, stop)

    @staticmethod
    def slice_input(prepared, start, stop):
        activation, activation_scale, dtype = prepared
        return activation[start:stop], activation_scale[start:stop], dtype


def _collect_w4a4_specs(state_dict, metadata=None):
    layers = _decode_quant_metadata(metadata)
    specs = []
    for key, weight in state_dict.items():
        if not key.endswith(".weight") or not _is_tensor_like(weight) or weight.dtype != torch.int8 or weight.ndim != 2:
            continue
        base = key[: -len(".weight")]
        scale = state_dict.get(base + ".weight_scale")
        if not _is_tensor_like(scale) or scale.numel() != weight.shape[0]:
            continue
        config = _find_layer_config(layers, base, state_dict)
        if not isinstance(config, dict) or config.get("format") != "convrot_w4a4":
            continue
        convrot_group_size = int(config.get("convrot_groupsize", 256))
        if (weight.shape[1] * 2) % convrot_group_size != 0:
            continue
        specs.append({
            "name": base,
            "weight": weight,
            "scale": scale,
            "convrot_group_size": convrot_group_size,
        })
    return specs


class _ConvRotW4A4HandlerModule:
    HANDLER_NAME = "convrot_w4a4"
    HANDLER_PRIORITY = 4
    W4A4_QTYPE = _W4A4_QTYPE
    QLinearConvRotW4A4 = QLinearConvRotW4A4

    @staticmethod
    def detect(state_dict, verboseLevel=1, metadata=None):
        specs = _collect_w4a4_specs(state_dict, metadata)
        return {
            "matched": bool(specs),
            "kind": "convrot_w4a4" if specs else "none",
            "details": {"count": len(specs), "names": [spec["name"] for spec in specs[:8]]},
        }

    @staticmethod
    def convert_to_quanto(state_dict, default_dtype, verboseLevel=1, detection=None, metadata=None):
        if detection is not None and not detection.get("matched", False):
            return {"state_dict": state_dict, "quant_map": {}}
        specs = _collect_w4a4_specs(state_dict, metadata)
        quant_map = {}
        for spec in specs:
            base = spec["name"]
            state_dict[base + ".weight._data"] = state_dict.pop(base + ".weight")
            state_dict[base + ".weight._scale"] = state_dict.pop(base + ".weight_scale")
            state_dict.pop(base + ".comfy_quant", None)
            device = spec["weight"].device
            state_dict[base + ".weight._convrot_group_size"] = torch.tensor(spec["convrot_group_size"], dtype=torch.int32, device=device)
            state_dict[base + _FUSED_SPLIT_MARKER_SUFFIX] = torch.empty(0, dtype=torch.uint8, device=device)
            state_dict[base + ".input_scale"] = torch.ones((), dtype=torch.float32, device=device)
            state_dict[base + ".output_scale"] = torch.ones((), dtype=torch.float32, device=device)
            qconfig = {"weights": _W4A4_QTYPE_NAME, "activations": "none"}
            quant_map[base] = qconfig
            quant_map[base + ".weight"] = qconfig
        return {"state_dict": state_dict, "quant_map": quant_map}

    @staticmethod
    def split_fused_weights(state_dict, fused_split_map, quantization_map=None, allowed_bases=None, default_dtype=None, verboseLevel=1):
        from mmgp import offload
        state_dict, split_bases = offload.sd_split_linear(
            state_dict,
            fused_split_map,
            split_fields={"weight._data": 0, "weight._scale": 0, "bias": 0},
            share_fields=("weight._convrot_group_size", "input_scale", "output_scale"),
            verboseLevel=verboseLevel,
            allowed_bases=allowed_bases,
            return_split_bases=True,
        )
        for base in split_bases:
            state_dict.pop(base + _FUSED_SPLIT_MARKER_SUFFIX, None)
        return state_dict, split_bases

    @staticmethod
    def apply_pre_quantization(model, state_dict, quantization_map, default_dtype=None, verboseLevel=1):
        for key in [k for k, v in state_dict.items() if k.endswith(_FUSED_SPLIT_MARKER_SUFFIX) and torch.is_tensor(v) and v.numel() == 0]:
            state_dict.pop(key)
        return quantization_map or {}, []

    @staticmethod
    def detect_quantization_label_from_filename(filename, verboseLevel=0):
        name = os.path.basename(str(filename)).lower() if filename else ""
        return "INT4 ConvRot W4A4" if ("int4" in name or "w4a4" in name) else ""


# ============================================================================
# 3. Patch Wan2GP's asym_w4a8_int8 to read .comfy_quant & ignore W6A8 layers
# ============================================================================
def _patch_asym_w4a8_comfy_quant():
    try:
        from shared.qtypes import asym_w4a8_int8
    except Exception:
        return
    if getattr(asym_w4a8_int8, "_h3_comfy_quant_patched", False):
        return

    orig_detect = asym_w4a8_int8.detect
    orig_convert = asym_w4a8_int8.convert_to_quanto

    def _merge_comfy_metadata(state_dict, metadata):
        layers = dict(_decode_quant_metadata(metadata))
        changed = False
        for key in state_dict:
            if not key.endswith(".comfy_quant"):
                continue
            base = key[: -len(".comfy_quant")]
            if base in layers:
                continue
            parsed = _decode_comfy_quant_tensor(state_dict[key])
            if parsed:
                layers[base] = parsed
                changed = True
        if not changed:
            return metadata
        merged = dict(metadata) if isinstance(metadata, dict) else {}
        merged["_quantization_metadata"] = {"layers": layers}
        return merged

    def patched_detect(state_dict, verboseLevel=1, metadata=None):
        merged_meta = _merge_comfy_metadata(state_dict, metadata)
        return orig_detect(state_dict, verboseLevel=verboseLevel, metadata=merged_meta)

    def patched_convert(state_dict, default_dtype, verboseLevel=1, detection=None, metadata=None):
        merged_meta = _merge_comfy_metadata(state_dict, metadata)
        res = orig_convert(state_dict, default_dtype, verboseLevel=verboseLevel, detection=detection, metadata=merged_meta)
        qmap = res.get("quant_map") or {}
        sd = res.get("state_dict") or state_dict
        for base in list(qmap):
            if not base.endswith(".weight"):
                sd.pop(base + ".comfy_quant", None)
        return res

    asym_w4a8_int8.detect = patched_detect
    asym_w4a8_int8.convert_to_quanto = patched_convert
    asym_w4a8_int8._h3_comfy_quant_patched = True


def _patch_nvfp4_comfy_quant():
    try:
        from shared.qtypes import nvfp4
    except Exception:
        return
    if getattr(nvfp4, "_h3_comfy_quant_patched", False):
        return
    orig_convert = nvfp4.convert_to_quanto

    def patched_convert(state_dict, default_dtype, verboseLevel=1, detection=None, *args, **kwargs):
        res = orig_convert(state_dict, default_dtype, verboseLevel=verboseLevel, detection=detection, *args, **kwargs)
        qmap = res.get("quant_map") or {}
        sd = res.get("state_dict") or state_dict
        for base in list(qmap):
            if not base.endswith(".weight"):
                sd.pop(base + ".comfy_quant", None)
        return res

    nvfp4.convert_to_quanto = patched_convert
    nvfp4._h3_comfy_quant_patched = True


def _as_handler_module(module_name: str, cls_obj) -> types.ModuleType:
    mod = types.ModuleType(module_name)
    for attr in dir(cls_obj):
        if not attr.startswith("__"):
            setattr(mod, attr, getattr(cls_obj, attr))
    return mod


_H3_ROW_PROJECTIONS_REGISTERED = False


def register_h3_quant_handlers(quant_router):
    """Register W6A8 INT8 + ConvRot W4A4 handlers and patch comfy_quant support on Wan2GP handlers."""
    global _H3_ROW_PROJECTIONS_REGISTERED
    from mmgp import offload

    _patch_asym_w4a8_comfy_quant()
    _patch_nvfp4_comfy_quant()

    sys.modules["h3_w6a8_int8"] = _as_handler_module("h3_w6a8_int8", _W6A8HandlerModule)
    sys.modules["h3_convrot_w4a4"] = _as_handler_module("h3_convrot_w4a4", _ConvRotW4A4HandlerModule)
    quant_router.register_handler("h3_w6a8_int8")
    quant_router.register_handler("h3_convrot_w4a4")
    if not _H3_ROW_PROJECTIONS_REGISTERED:
        offload.register_row_projection(_W6A8RowProjection())
        offload.register_row_projection(_ConvRotW4A4RowProjection())
        _H3_ROW_PROJECTIONS_REGISTERED = True
