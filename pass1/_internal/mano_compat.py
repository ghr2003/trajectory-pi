"""Chumpy/torch-free pickle loader extracted for Pass 1 real_rgb_bridge."""
from __future__ import annotations

import io
import pickle
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from library.common import GateError

_TORCH_STORAGE_DTYPES: dict[str, np.dtype[Any]] = {
    "FloatStorage": np.dtype("<f4"), "DoubleStorage": np.dtype("<f8"),
    "HalfStorage": np.dtype("<f2"), "LongStorage": np.dtype("<i8"),
    "IntStorage": np.dtype("<i4"), "ShortStorage": np.dtype("<i2"),
    "CharStorage": np.dtype("<i1"), "ByteStorage": np.dtype("<u1"),
    "BoolStorage": np.dtype("?"), "BFloat16Storage": np.dtype("<u2"),
    "UntypedStorage": np.dtype("<u1"),
}
_TORCH_DTYPE_NAMES: dict[str, np.dtype[Any]] = {
    "float32": np.dtype("<f4"), "float": np.dtype("<f4"), "float64": np.dtype("<f8"),
    "double": np.dtype("<f8"), "float16": np.dtype("<f2"), "half": np.dtype("<f2"),
    "int64": np.dtype("<i8"), "long": np.dtype("<i8"), "int32": np.dtype("<i4"),
    "int": np.dtype("<i4"), "int16": np.dtype("<i2"), "short": np.dtype("<i2"),
    "int8": np.dtype("<i1"), "uint8": np.dtype("<u1"), "bool": np.dtype("?"),
    "bfloat16": np.dtype("<u2"),
}


class _ChumpyStub:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if args:
            self._init_args = args
        if kwargs:
            self.__dict__.update(kwargs)

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, tuple) and len(state) == 2:
            for s in state:
                if isinstance(s, dict):
                    self.__dict__.update(s)
        else:
            self._raw_state = state


_CHUMPY_STUB_CACHE: dict[tuple[str, str], type[_ChumpyStub]] = {}


def _get_chumpy_stub_class(module: str, name: str) -> type[_ChumpyStub]:
    key = (module, name)
    cls = _CHUMPY_STUB_CACHE.get(key)
    if cls is None:
        cls = type(f"_ChumpyStub_{name}", (_ChumpyStub,), {"_chumpy_module": module, "_chumpy_name": name})
        _CHUMPY_STUB_CACHE[key] = cls
    return cls


class _TorchStoragePlaceholder:
    def __init__(self, name: str) -> None:
        self.name = name
        self.dtype = _TORCH_STORAGE_DTYPES.get(name)


class _TorchDTypePlaceholder:
    def __init__(self, name: str, np_dtype: np.dtype[Any]) -> None:
        self.name = name
        self.np_dtype = np_dtype


class _TorchTypedStorageStub:
    def __new__(cls, *args: Any, wrap_storage: Any = None, dtype: Any = None, **_kwargs: Any) -> np.ndarray:
        raw = wrap_storage if wrap_storage is not None else (args[0] if args else None)
        if raw is None:
            return np.empty((0,), dtype=np.float32)
        arr = np.asarray(raw)
        if isinstance(dtype, _TorchDTypePlaceholder):
            if dtype.name == "bfloat16":
                return (np.frombuffer(arr.tobytes(), dtype="<u2").astype(np.uint32) << 16).view(np.float32).copy()
            return np.frombuffer(arr.tobytes(), dtype=dtype.np_dtype).copy()
        return arr.reshape(-1).copy()


def _decode_torch_storage_from_bytes(raw_bytes: bytes) -> np.ndarray:
    buf = io.BytesIO(raw_bytes)
    if zipfile.is_zipfile(buf):
        buf.seek(0)
        with zipfile.ZipFile(buf, "r") as zf:
            pkl_names = [n for n in zf.namelist() if n.endswith("data.pkl")]
            if not pkl_names:
                raise GateError("unsupported_torch_storage_archive_missing_data_pkl")
            prefix = pkl_names[0][: -len("data.pkl")]

            class _StorageZipUnpickler(_CompatUnpickler):
                def persistent_load(self, saved_id: Any) -> np.ndarray:
                    if not isinstance(saved_id, tuple) or len(saved_id) < 5 or saved_id[0] != "storage":
                        raise GateError("unsupported_torch_persistent_storage_id")
                    st, key, numel = saved_id[1], saved_id[2], int(saved_id[4])
                    sname = st.name if isinstance(st, _TorchStoragePlaceholder) else (st.__name__ if isinstance(st, type) else str(st))
                    dtype = _TORCH_STORAGE_DTYPES.get(sname)
                    if dtype is None:
                        raise GateError(f"unsupported_torch_storage_type:{sname}")
                    raw_data = zf.read(f"{prefix}data/{key}")
                    if sname == "BFloat16Storage":
                        return (np.frombuffer(raw_data, dtype="<u2", count=numel).astype(np.uint32) << 16).view(np.float32).copy()
                    return np.frombuffer(raw_data, dtype=dtype, count=numel).copy()

            return np.asarray(_StorageZipUnpickler(io.BytesIO(zf.read(pkl_names[0])), encoding="latin1").load())
    raise GateError("legacy_torch_storage_requires_torch_or_zip_format")


def _rebuild_torch_tensor(storage: Any, storage_offset: int, size: Any, stride: Any, *_extra: Any) -> np.ndarray:
    arr = np.asarray(storage).reshape(-1)
    shape, strides_el, offset = tuple(int(s) for s in size), tuple(int(st) for st in stride), int(storage_offset)
    if not shape:
        return arr[offset].copy()
    if any(s == 0 for s in shape):
        return np.empty(shape, dtype=arr.dtype)
    view = np.lib.stride_tricks.as_strided(arr[offset:], shape=shape, strides=tuple(st * arr.dtype.itemsize for st in strides_el))
    return np.array(view, copy=True)


class _CompatUnpickler(pickle.Unpickler):
    def __init__(self, file: Any, *, encoding: str = "latin1", stub_torch: bool = True) -> None:
        super().__init__(file, encoding=encoding)
        self._stub_torch = stub_torch

    def find_class(self, module: str, name: str) -> Any:
        if module == "chumpy" or module.startswith("chumpy."):
            return _get_chumpy_stub_class(module, name)
        if self._stub_torch and (module == "torch" or module.startswith("torch.")):
            if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor_v3", "_rebuild_tensor"):
                return _rebuild_torch_tensor
            if module == "torch._utils" and name == "_rebuild_parameter":
                return lambda data, *_e: np.asarray(data)
            if module == "torch.storage" and name == "_load_from_bytes":
                return _decode_torch_storage_from_bytes
            if module == "torch.storage" and name == "_TypedStorage":
                return _TorchTypedStorageStub
            if module == "torch" and name in _TORCH_DTYPE_NAMES:
                return _TorchDTypePlaceholder(name, _TORCH_DTYPE_NAMES[name])
            if name in _TORCH_STORAGE_DTYPES:
                return _TorchStoragePlaceholder(name)
            return _get_chumpy_stub_class(module, name)
        return super().find_class(module, name)


def load_pickle_compat(source: str | Path | bytes | io.BytesIO, *, encoding: str = "latin1", prefer_native_torch: bool = False) -> Any:
    if isinstance(source, (str, Path)):
        raw_bytes = Path(source).resolve(strict=True).read_bytes()
    elif isinstance(source, bytes):
        raw_bytes = source
    elif isinstance(source, io.BytesIO):
        raw_bytes = source.getvalue()
    else:
        raise GateError("unsupported_pickle_source_type")
    if prefer_native_torch:
        try:
            return _CompatUnpickler(io.BytesIO(raw_bytes), encoding=encoding, stub_torch=False).load()
        except ModuleNotFoundError:
            pass
    return _CompatUnpickler(io.BytesIO(raw_bytes), encoding=encoding, stub_torch=True).load()
