"""NPZ/NPY 权重的流式解包读取器（仅依赖 NumPy + 标准库 zipfile）。

换入内存约束（见 app/engine.py 的 AdapterManager）：

* NPZ 是 ZIP 归档，里面每个 ``A.npy`` / ``B.npy`` 是一个 NPY 成员。
* 本读取器**不使用** ``np.load`` 一次性把成员读成 ``bytes`` 再反序列化，
  而是：先只读 NPY 头拿到形状/dtype，然后按固定大小的块
  （:data:`STREAM_CHUNK_BYTES`，默认 64 KiB，与秩无关）从 ZIP 流中
  逐块读取载荷，直接写入预先分配好的目标 float64 矩阵。
* 因此除“新适配器自己的一套 A/B 矩阵”（大小随秩增长，这是换入后必须驻留的
  那一套）之外，解包/暂存路径上的额外缓冲只有固定大小的读块与 NPY 头，
  **不随秩增长**；也不会产生第二份秩相关的完整拷贝。
* 不使用 pickle / ``allow_pickle``：NPY 头用 ``ast.literal_eval`` 解析，
  object dtype 一律拒绝。

所有归档级问题统一抛 :class:`WeightArchiveError`，由 AdapterManager 映射为
``ADAPTER_NOT_FOUND`` / ``ADAPTER_UNREADABLE`` / ``ADAPTER_SHAPE``。
"""
from __future__ import annotations

import ast
import struct
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

#: 流式解包块上限（字节）。固定值，绝不随适配器秩变化。
STREAM_CHUNK_BYTES = 64 * 1024

#: NPY 头允许的最大长度（远大于实际头；头里只有形状/dtype 文本，与秩无关）。
MAX_NPY_HEADER_BYTES = 1 << 20

_NPY_MAGIC = b"\x93NUMPY"


class WeightArchiveError(Exception):
    """NPZ/NPY 归档无法按 LoRA 权重约定读取。

    kind:
      * ``not_found`` —— 路径不存在（调用方通常先做 exists 检查）；
      * ``unreadable`` —— 不是合法 ZIP/NPZ、成员缺失、CRC 失败、NPY 结构/dtype 不支持。
    """

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


@dataclass(frozen=True)
class NpyHeader:
    shape: tuple[int, ...]
    dtype: np.dtype
    fortran_order: bool


@dataclass
class LoadReport:
    """一次 materialize 读取的缓冲/流量审计信息（供 /api/state 与核对脚本观测）。"""

    chunk_bytes: int
    chunk_elements: int
    chunks_a: int
    chunks_b: int
    canonical_bytes: int
    streamed_payload_bytes: int

    def to_dict(self) -> dict[str, int]:
        return {
            "stream_chunk_bytes": self.chunk_bytes,
            "stream_chunk_elements": self.chunk_elements,
            "chunks_a": self.chunks_a,
            "chunks_b": self.chunks_b,
            "canonical_ab_bytes": self.canonical_bytes,
            "streamed_payload_bytes": self.streamed_payload_bytes,
        }


@dataclass
class LoRAWeights:
    A: np.ndarray  # (r, D) float64，规范 dtype
    B: np.ndarray  # (C, r) float64
    alpha: float
    report: LoadReport


@dataclass(frozen=True)
class ArchiveProbe:
    """Phase-1 预检结果：只有形状/标量元数据，不持有任何秩相关数组。"""

    a_shape: tuple[int, ...]
    b_shape: tuple[int, ...]
    alpha: float
    chunk_bytes: int


def _read_exact(stream: Any, size: int) -> bytes:
    """从类文件流精确读满 size 字节；提前 EOF 抛 WeightArchiveError。"""
    parts: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        parts.append(chunk)
        remaining -= len(chunk)
    data = b"".join(parts)
    if len(data) != size:
        raise WeightArchiveError(
            "unreadable",
            f"权重归档载荷被截断：期望 {size} 字节，实际读到 {len(data)} 字节",
        )
    return data


def _parse_npy_header(stream: Any) -> NpyHeader:
    """从 NPY 流的当前位置解析头（magic/版本/头长度/头字典），不读载荷。"""
    magic = _read_exact(stream, 6)
    if magic != _NPY_MAGIC:
        raise WeightArchiveError("unreadable", "不是合法的 NPY 数组成员（magic 不匹配）")
    version = _read_exact(stream, 2)
    major, minor = version[0], version[1]
    if major == 1:
        header_len = struct.unpack("<H", _read_exact(stream, 2))[0]
    elif major == 2:
        header_len = struct.unpack("<I", _read_exact(stream, 4))[0]
    else:
        raise WeightArchiveError("unreadable", f"不支持的 NPY 版本 {major}.{minor}")
    if header_len <= 0 or header_len > MAX_NPY_HEADER_BYTES:
        raise WeightArchiveError("unreadable", f"NPY 头长度非法: {header_len}")
    header_raw = _read_exact(stream, header_len)
    try:
        header = ast.literal_eval(header_raw.decode("utf-8").strip())
    except (UnicodeDecodeError, SyntaxError, ValueError) as exc:
        raise WeightArchiveError("unreadable", f"NPY 头不是合法的 Python 字典文本: {exc}") from exc
    if not isinstance(header, dict) or "descr" not in header or "shape" not in header:
        raise WeightArchiveError("unreadable", "NPY 头缺少 descr/shape 字段")
    try:
        dtype = np.dtype(header["descr"])
        shape = tuple(int(d) for d in header["shape"])
    except (TypeError, ValueError) as exc:
        raise WeightArchiveError("unreadable", f"NPY 头 dtype/shape 无法解析: {exc}") from exc
    if any(d < 0 for d in shape):
        raise WeightArchiveError("unreadable", f"NPY shape 含负数维度: {shape}")
    if dtype.hasobject or dtype.kind == "O":
        raise WeightArchiveError(
            "unreadable",
            "权重含 object/pickle 数组，本服务拒绝反序列化（仅支持数值 A/B/alpha）",
        )
    if dtype.kind not in ("f", "i", "u"):
        raise WeightArchiveError("unreadable", f"不支持的权重 dtype: {dtype.str}（仅支持浮点/整数）")
    return NpyHeader(shape=shape, dtype=dtype, fortran_order=bool(header.get("fortran_order", False)))


def _member_map(zf: zipfile.ZipFile) -> dict[str, str]:
    """逻辑键（A/B/alpha）-> ZIP 成员名；兼容 np.savez 的 ``A.npy`` 命名。"""
    mapping: dict[str, str] = {}
    for name in zf.namelist():
        if name.endswith(".npy"):
            mapping.setdefault(Path(name).stem, name)
    return mapping


def _read_npy_into_float64(stream: Any, header: NpyHeader) -> np.ndarray:
    """按固定块流式读取 NPY 载荷，写入新分配的 float64 规范矩阵。

    输出矩阵是本次读取唯一随秩增长的缓冲；每个读块固定 <= STREAM_CHUNK_BYTES。
    """
    out = np.empty(header.shape, dtype=np.float64,
                   order="F" if header.fortran_order else "C")
    flat = out.ravel(order="F" if header.fortran_order else "C")
    total = int(flat.size)
    itemsize = int(header.dtype.itemsize)
    chunk_elems = max(1, STREAM_CHUNK_BYTES // itemsize)
    chunk_bytes = chunk_elems * itemsize

    offset = 0
    while offset < total:
        want_elems = min(chunk_elems, total - offset)
        want_bytes = want_elems * itemsize
        raw = _read_exact(stream, want_bytes)
        try:
            src = np.frombuffer(raw, dtype=header.dtype)
        except ValueError as exc:
            raise WeightArchiveError("unreadable", f"NPY 载荷块无法按 {header.dtype.str} 解析: {exc}") from exc
        if src.size != want_elems:
            raise WeightArchiveError(
                "unreadable",
                f"NPY 载荷元素数不符：块期望 {want_elems}，实际 {src.size}",
            )
        # 赋值时完成端序/数值类型转换；目标为 float64，逐块写入，无秩相关暂存。
        flat[offset:offset + want_elems] = src
        offset += want_elems
    return out


def _read_scalar_alpha(zf: zipfile.ZipFile, member: str) -> float:
    with zf.open(member) as stream:
        header = _parse_npy_header(stream)
        arr = _read_npy_into_float64(stream, header)
    if arr.shape != ():
        raise WeightArchiveError("unreadable", f"alpha 必须是 0-d 标量，实际形状 {arr.shape}")
    value = float(arr.item())
    if not np.isfinite(value) or value == 0.0:
        raise WeightArchiveError("unreadable", f"alpha 非法: {value}")
    return value


def _open_zip(path: Path) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(path)
    except FileNotFoundError as exc:
        raise WeightArchiveError("not_found", f"权重文件不存在: {path}") from exc
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        raise WeightArchiveError(
            "unreadable", f"不是合法的 ZIP/NPZ 归档（{path.name}）：{exc}"
        ) from exc


def probe_lora_archive(path: Path | str) -> ArchiveProbe:
    """Phase-1 预检：完整性 CRC 全量流式扫描 + 解析 A/B/alpha 头。

    不保留 A/B 数组；``testzip`` 与后续头解析都使用固定大小内部缓冲。
    归档损坏/成员缺失在这里就会抛出，调用方据此**不触碰当前驻留槽**。
    """
    path = Path(path)
    zf = _open_zip(path)
    try:
        with zf:
            # 全量 CRC 校验：逐成员流式读完，坏 CRC/截断会抛 BadZipFile/zlib.error。
            try:
                bad_member = zf.testzip()
            except (zipfile.BadZipFile, OSError, EOFError, zlib.error) as exc:
                raise WeightArchiveError(
                    "unreadable", f"归档完整性校验失败（{path.name}）：{exc}"
                ) from exc
            if bad_member is not None:
                raise WeightArchiveError(
                    "unreadable", f"归档成员 '{bad_member}' CRC 校验失败，文件已损坏"
                )

            members = _member_map(zf)
            missing = [k for k in ("A", "B") if k not in members]
            if missing:
                raise WeightArchiveError(
                    "unreadable",
                    f"NPZ 归档 {path.name} 缺少必需成员 {missing}（需要 A.npy 与 B.npy）",
                )
            with zf.open(members["A"]) as stream:
                a_header = _parse_npy_header(stream)
            with zf.open(members["B"]) as stream:
                b_header = _parse_npy_header(stream)
            alpha = 1.0
            if "alpha" in members:
                alpha = _read_scalar_alpha(zf, members["alpha"])
            return ArchiveProbe(
                a_shape=a_header.shape,
                b_shape=b_header.shape,
                alpha=alpha,
                chunk_bytes=STREAM_CHUNK_BYTES,
            )
    except WeightArchiveError:
        raise
    except (KeyError, ValueError, struct.error, zipfile.BadZipFile, zlib.error) as exc:
        raise WeightArchiveError("unreadable", f"NPZ/NPY 结构无法解析（{path.name}）：{exc}") from exc


def read_lora_weights(path: Path | str) -> LoRAWeights:
    """完整解包一套 LoRA 的 A/B（规范 float64）与 alpha；固定块流式写入。"""
    path = Path(path)
    zf = _open_zip(path)
    try:
        with zf:
            members = _member_map(zf)
            missing = [k for k in ("A", "B") if k not in members]
            if missing:
                raise WeightArchiveError(
                    "unreadable", f"NPZ 归档 {path.name} 缺少必需成员 {missing}（需要 A.npy 与 B.npy）"
                )

            chunks_a = chunks_b = 0
            streamed = 0
            with zf.open(members["A"]) as stream:
                a_header = _parse_npy_header(stream)
                a_itemsize = int(a_header.dtype.itemsize)
                a_chunk_elems = max(1, STREAM_CHUNK_BYTES // a_itemsize)
                A = _read_npy_into_float64(stream, a_header)
                chunks_a = (int(A.size) + a_chunk_elems - 1) // a_chunk_elems
                streamed += int(A.size) * a_itemsize

            with zf.open(members["B"]) as stream:
                b_header = _parse_npy_header(stream)
                b_itemsize = int(b_header.dtype.itemsize)
                b_chunk_elems = max(1, STREAM_CHUNK_BYTES // b_itemsize)
                B = _read_npy_into_float64(stream, b_header)
                chunks_b = (int(B.size) + b_chunk_elems - 1) // b_chunk_elems
                streamed += int(B.size) * b_itemsize

            alpha = 1.0
            if "alpha" in members:
                alpha = _read_scalar_alpha(zf, members["alpha"])

            report = LoadReport(
                chunk_bytes=STREAM_CHUNK_BYTES,
                chunk_elements=max(1, STREAM_CHUNK_BYTES // 8),
                chunks_a=chunks_a,
                chunks_b=chunks_b,
                canonical_bytes=int(A.nbytes + B.nbytes),
                streamed_payload_bytes=int(streamed),
            )
            return LoRAWeights(A=A, B=B, alpha=alpha, report=report)
    except WeightArchiveError:
        raise
    except (KeyError, ValueError, struct.error, zipfile.BadZipFile, OSError, zlib.error) as exc:
        raise WeightArchiveError("unreadable", f"NPZ/NPY 解包失败（{path.name}）：{exc}") from exc
