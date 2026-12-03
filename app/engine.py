"""NumPy 推理引擎。

模型结构（全部为固定/本地权重，无深度学习框架依赖）：

  共享底模（每条产线、每个批次共用一份）：
      z0 = X @ W0.T + b0                 # W0: (C, D) 固定线性分类头
  产线 LoRA 低秩增量（作用于同一分类头）：
      Δz = (alpha / r) * (X_l @ A.T) @ B.T
      A: (r, D), B: (C, r)               # r 为该适配器的秩
  最终 logits = z0[该行] + Δz[该行]，softmax 得类别概率。

关键并发/内存约束（换入过程已按“两阶段提交”重写）：
  * 每个提交批次只对“本批全部有效行堆叠后的 X”做一次底模前向（BaseHead.forward
    在一次 process 中恰好调用一次）；
  * AdapterManager 只有一个 _resident 槽位，所有换线都在同一把 threading.Lock
    内串行完成；换入分三个阶段：
      1) probe：用固定 64KiB 块流式校验新 NPZ 的归档完整性（CRC）与 A/B 形状，
         此阶段不保留任何秩相关数组；文件缺失/损坏/形状不符都在这里失败，
         **当前驻留的旧适配器原封不动**（即使旧权重源文件已被移走，旧 A/B
         仍在槽内，原产线再次提交照样命中、出原分数）；
      2) detach+materialize：probe 通过后先把逻辑槽腾空（旧 Adapter 失去唯一
         强引用并立即释放其 A/B），再用固定块流式解包新 A/B 到规范 float64
         矩阵——解包/暂存缓冲大小固定，不随秩增长；任意时刻进程内完整 A/B
         集合至多一套；
      3) commit：新 Adapter 原子写入唯一槽位，随后才计算增量。
  * 并发批次的 apply 临界区串行，两个并发批次也不会同时换入或共存两套适配器；
    _swap 遥测与 slot_weight_bytes 提供无锁观测点（/api/state、/api/swap-status）。
  * 适配器缺失/损坏/形状不符时抛 AdapterError（apply 内转成 failed event），
    由编排层只把该产线分组的行标记为失败，其他产线与底模结果不受影响。
"""
from __future__ import annotations

import json
import threading
import time
import uuid
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from . import weights_io
from .config import MODEL_CONFIG_PATH, REGISTRY_PATH, WEIGHTS_DIR
from .parsing import ParsedRow


class BaseWeightError(RuntimeError):
    """共享底模权重无法加载/形状错误（底模是所有行的共同依赖，属服务级故障）。"""


class AdapterError(Exception):
    """LoRA 适配器权重问题；code 供前端/测试分类。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class Adapter:
    line: str
    file: str
    rank: int
    A: np.ndarray  # (r, D)
    B: np.ndarray  # (C, r)
    alpha: float
    scale: float   # alpha / r
    label: Optional[str] = None

    def delta_logits(self, X: np.ndarray) -> np.ndarray:
        """X: (n, D) -> Δlogits: (n, C)。逐行点积，行之间互不耦合。"""
        return (X @ self.A.T) @ self.B.T * self.scale

    def array_bytes(self) -> int:
        return int(self.A.nbytes + self.B.nbytes)


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


class Stats:
    """进程级累计计数（线程安全）。页面同时展示“本批”与“服务累计”两组数。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.batches_total = 0
        self.base_forwards_total = 0
        self.adapter_loads_total = 0       # 成功从磁盘加载 LoRA 的次数
        self.adapter_load_failures_total = 0
        self.adapter_resident_hits_total = 0  # 命中单槽驻留、未读盘的次数
        self.adapter_swaps_total = 0       # 成功完成“产线 A -> 产线 B”换入的次数
        self.rows_total = 0
        self.rows_ok_total = 0
        self.rows_failed_total = 0

    def inc_base_forward(self) -> None:
        with self._lock:
            self.base_forwards_total += 1

    def inc_adapter_load(self) -> None:
        with self._lock:
            self.adapter_loads_total += 1

    def inc_adapter_failure(self) -> None:
        with self._lock:
            self.adapter_load_failures_total += 1

    def inc_resident_hit(self) -> None:
        with self._lock:
            self.adapter_resident_hits_total += 1

    def inc_swap(self) -> None:
        with self._lock:
            self.adapter_swaps_total += 1

    def record_batch(self, total: int, ok: int, failed: int) -> None:
        with self._lock:
            self.batches_total += 1
            self.rows_total += total
            self.rows_ok_total += ok
            self.rows_failed_total += failed

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "batches_total": self.batches_total,
                "base_forwards_total": self.base_forwards_total,
                "adapter_loads_total": self.adapter_loads_total,
                "adapter_load_failures_total": self.adapter_load_failures_total,
                "adapter_resident_hits_total": self.adapter_resident_hits_total,
                "adapter_swaps_total": self.adapter_swaps_total,
                "rows_total": self.rows_total,
                "rows_ok_total": self.rows_ok_total,
                "rows_failed_total": self.rows_failed_total,
            }


class BaseHead:
    """共享固定线性分类头（底模前向）。"""

    def __init__(self, model_cfg: dict[str, Any], weights_dir: Path):
        self.dim = int(model_cfg["feature_dim"])
        self.num_classes = int(model_cfg["num_classes"])
        self.classes = list(model_cfg["classes"])
        self.labels_zh = list(model_cfg.get("class_labels_zh", self.classes))
        weight_file = model_cfg.get("base_weight_file", "base_head.npz")
        path = Path(weight_file)
        if not path.is_absolute():
            path = Path(weights_dir) / path
        if not path.exists():
            raise BaseWeightError(f"底模权重不存在: {path}")
        try:
            data = np.load(path, allow_pickle=False)
            W = np.asarray(data["W"], dtype=np.float64)
            b = np.asarray(data["b"], dtype=np.float64)
        except (OSError, zipfile.BadZipFile, KeyError, ValueError) as exc:
            raise BaseWeightError(f"底模权重无法读取 {path}: {exc}") from exc
        if W.shape != (self.num_classes, self.dim):
            raise BaseWeightError(
                f"底模 W 形状错误: 期望 {(self.num_classes, self.dim)}，实际 {W.shape}"
            )
        if b.shape != (self.num_classes,):
            raise BaseWeightError(
                f"底模 b 形状错误: 期望 {(self.num_classes,)}，实际 {b.shape}"
            )
        self.W = W
        self.b = b
        self.file = path.name

    def forward(self, X: np.ndarray) -> np.ndarray:
        """一批堆叠特征的唯一一次底模前向，返回 (N, C) logits。"""
        return X @ self.W.T + self.b


class AdapterManager:
    """单槽 LoRA 驻留管理器（换入两阶段提交）。

    内存不变量（在换入的每个时刻都成立）：
      * ``self._resident`` 是唯一提交的完整 A/B 集合；逻辑槽数恒为 1；
      * probe 阶段只做流式校验，不分配秩相关数组，旧驻留不受影响；
      * materialize 前先把 ``_resident`` 置空并释放旧 Adapter 的强引用，
        随后新 A/B 才按固定块解包分配——因此切换峰值中完整 A/B 集合至多一套；
      * 所有状态迁移都在 ``self._lock`` 内串行，并发批次不可能交错换入。

    ``_swap`` / ``slot_weight_bytes`` 另提供无锁只读观测，供页面轮询与
    核对脚本在换入窗口内采样。
    """

    def __init__(self, registry: dict[str, Any], weights_dir: Path, model_cfg: dict[str, Any],
                 stats: Stats):
        self.registry: dict[str, dict[str, Any]] = registry.get("lines", {}) or {}
        self.weights_dir = Path(weights_dir)
        self.dim = int(model_cfg["feature_dim"])
        self.num_classes = int(model_cfg["num_classes"])
        self.stats = stats
        self._lock = threading.Lock()
        self._resident: Optional[Adapter] = None
        # 换入遥测：None 表示当前没有换入；否则为阶段字典（引用整体替换，可无锁读）。
        self._swap: Optional[dict[str, Any]] = None
        # 当前槽位 A/B 字节数；换入 detach 瞬间为 0，commit 后为新适配器大小。
        # 纯 int 赋值在 CPython 下原子，供采样线程无锁读取。
        self.slot_weight_bytes: int = 0
        # 可选观测钩子：observer(event_dict)，在锁内各换入阶段回调（测试/实测用）。
        self.observer: Optional[Callable[[dict[str, Any]], None]] = None
        # 最近一次成功解包的审计信息（块大小/块数/规范矩阵字节数）。
        self.last_load_report: Optional[dict[str, Any]] = None

    # ---- 状态观测（供 /api/state 与并发测试） ----
    @property
    def resident_line(self) -> Optional[str]:
        with self._lock:
            return self._resident.line if self._resident is not None else None

    def swap_status(self) -> dict[str, Any]:
        """无锁换入遥测（页面高频轮询/内存采样用，允许读到过渡态）。"""
        resident = self._resident
        return {
            "swap_active": self._swap is not None,
            "swap": dict(self._swap) if self._swap is not None else None,
            "resident_line": resident.line if resident is not None else None,
            "resident_rank": resident.rank if resident is not None else None,
            "slot_weight_bytes": int(self.slot_weight_bytes),
            "unpack_chunk_bytes": weights_io.STREAM_CHUNK_BYTES,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            a = self._resident
            return {
                "lora_resident_slots": 1,
                "resident_line": a.line if a is not None else None,
                "resident_rank": a.rank if a is not None else None,
                "resident_file": a.file if a is not None else None,
                "resident_array_bytes": a.array_bytes() if a is not None else 0,
                "resident_A_bytes": int(a.A.nbytes) if a is not None else 0,
                "resident_B_bytes": int(a.B.nbytes) if a is not None else 0,
                "slot_weight_bytes": int(self.slot_weight_bytes),
                # 换入过程遥测（持锁快照通常在换入结束后被读取；实时过渡看 /api/swap-status）
                "swap": dict(self._swap) if self._swap is not None else None,
                # 解包路径固定块缓冲上限：与秩无关
                "unpack_chunk_bytes": weights_io.STREAM_CHUNK_BYTES,
                "max_complete_weight_sets": 1,
                "last_load_report": dict(self.last_load_report) if self.last_load_report else None,
            }

    def _observe(self, event: dict[str, Any]) -> None:
        if self.observer is not None:
            try:
                self.observer(event)
            except Exception:  # noqa: BLE001 - 观测钩子不得影响推理主路径
                pass

    def registry_view(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for line, spec in self.registry.items():
            rel = spec.get("file") or f"{line}.npz"
            path = Path(rel)
            if not path.is_absolute():
                path = self.weights_dir / path
            out.append({
                "line": line,
                "label": spec.get("label", ""),
                "role": spec.get("role", ""),
                "file": rel,
                "resolved_path": str(path),
                "rank_hint": spec.get("rank_hint"),
                "file_exists": path.exists(),
                "size_bytes": path.stat().st_size if path.exists() else 0,
            })
        return out

    # ---- 加载与校验 ----
    def _resolve_path(self, spec: dict[str, Any], line: str) -> Path:
        rel = spec.get("file") or f"{line}.npz"
        path = Path(rel)
        return path if path.is_absolute() else self.weights_dir / path

    def _shape_problems(self, line: str, fname: str,
                        a_shape: tuple[int, ...], b_shape: tuple[int, ...],
                        alpha: float) -> list[str]:
        """A/B 形状与 alpha 校验；返回人类可读问题列表（空=通过）。"""
        problems: list[str] = []
        if len(a_shape) != 2 or len(b_shape) != 2:
            problems.append(f"A/B 必须都是二维数组，实际 A.shape={a_shape}, B.shape={b_shape}")
            return problems  # 后续解包依赖二维
        rank_a, dim_a = a_shape
        classes_b, rank_b = b_shape
        if dim_a != self.dim:
            problems.append(f"A.shape[1]={dim_a} 与特征维度 {self.dim} 不符")
        if classes_b != self.num_classes:
            problems.append(f"B.shape[0]={classes_b} 与类别数 {self.num_classes} 不符")
        if rank_a != rank_b:
            problems.append(f"A.shape[0]={rank_a} 与 B.shape[1]={rank_b} 秩不一致")
        if not np.isfinite(alpha) or alpha == 0.0:
            problems.append(f"alpha 非法: {alpha}")
        return problems

    def _raise_shape_error(self, line: str, fname: str, problems: list[str]) -> None:
        raise AdapterError(
            "ADAPTER_SHAPE",
            f"产线 '{line}' 的 LoRA 形状校验失败（{fname}）：" + "；".join(problems),
        )

    def _probe_candidate_locked(self, line: str, spec: dict[str, Any]) -> weights_io.ArchiveProbe:
        """Phase 1：缺失/归档损坏/形状不符都在这里抛出 AdapterError。

        全程固定块流式读取，不分配 A/B 秩相关数组；调用方保证此刻尚未改动驻留槽。
        """
        path = self._resolve_path(spec, line)
        if not path.exists():
            raise AdapterError(
                "ADAPTER_NOT_FOUND",
                f"产线 '{line}' 的 LoRA 权重文件读不到：{path} 不存在",
            )
        try:
            probe = weights_io.probe_lora_archive(path)
        except weights_io.WeightArchiveError as exc:
            code = "ADAPTER_NOT_FOUND" if exc.kind == "not_found" else "ADAPTER_UNREADABLE"
            raise AdapterError(
                code,
                f"产线 '{line}' 的权重文件无法读取/不是合法 NumPy 权重（{path.name}）：{exc.message}",
            ) from exc
        problems = self._shape_problems(line, path.name, probe.a_shape, probe.b_shape, probe.alpha)
        if problems:
            self._raise_shape_error(line, path.name, problems)
        return probe

    def _load_adapter_locked(self, line: str, spec: dict[str, Any]) -> Adapter:
        """Phase 2：把已通过预检的归档按固定块流式解包为规范 float64 Adapter。

        调用方必须持有 self._lock（或在单线程测试中直接调用）。
        方法名/签名保留，scripts/verify.py 的加载 spy 仍包裹此方法观测串行度。
        """
        path = self._resolve_path(spec, line)
        if not path.exists():
            raise AdapterError(
                "ADAPTER_NOT_FOUND",
                f"产线 '{line}' 的 LoRA 权重文件读不到：{path} 不存在",
            )
        try:
            weights = weights_io.read_lora_weights(path)
        except weights_io.WeightArchiveError as exc:
            code = "ADAPTER_NOT_FOUND" if exc.kind == "not_found" else "ADAPTER_UNREADABLE"
            raise AdapterError(
                code,
                f"产线 '{line}' 的权重文件无法读取/不是合法 NumPy 权重（{path.name}）：{exc.message}",
            ) from exc

        problems = self._shape_problems(
            line, path.name, weights.A.shape, weights.B.shape, weights.alpha
        )
        if problems:
            self._raise_shape_error(line, path.name, problems)

        rank_a, _ = weights.A.shape
        self.last_load_report = {
            "line": line,
            "file": path.name,
            "rank": int(rank_a),
            **weights.report.to_dict(),
        }
        return Adapter(
            line=line, file=path.name, rank=int(rank_a),
            A=weights.A, B=weights.B, alpha=weights.alpha,
            scale=weights.alpha / rank_a, label=spec.get("label"),
        )

    def _fail_event(self, line: str, label: Optional[str], exc: AdapterError,
                    spec: Optional[dict[str, Any]], **extra: Any) -> dict[str, Any]:
        event: dict[str, Any] = {
            "line": line,
            "label": label,
            "state": "failed",
            "error_code": exc.code,
            "error": exc.message,
            "file": (spec or {}).get("file"),
        }
        event.update(extra)
        return event

    def apply(self, line: str, X: np.ndarray) -> tuple[Optional[np.ndarray], dict[str, Any]]:
        """对某产线分组计算 LoRA 增量（换入两阶段提交，全程持锁）。

        返回 (delta_logits, event)。适配器任何问题都转成 event["state"]=="failed"，
        不抛出，便于编排层做行级隔离。

        换入内存时序（新线 != 驻留线时）：
          probe（旧槽不动，仅固定块缓冲）→ 校验失败：旧槽原样保留；
          detach（_resident 置空，旧 Adapter 引用释放）→ materialize（固定块
          流式解包新 A/B，唯一秩相关缓冲就是新一套）→ commit（原子入槽）→ 计算。
        """
        label = self.registry.get(line, {}).get("label")
        event: dict[str, Any] = {"line": line, "label": label}
        with self._lock:
            current = self._resident
            if current is not None and current.line == line:
                adapter = current
                state = "resident_hit"
                self.stats.inc_resident_hit()
                delta = adapter.delta_logits(X)
                event.update(
                    state=state,
                    rank=adapter.rank,
                    alpha=adapter.alpha,
                    scale=adapter.scale,
                    file=adapter.file,
                    array_bytes=adapter.array_bytes(),
                    swap_from=None,
                    swapped=False,
                )
                return delta, event

            prev_line = current.line if current is not None else None
            spec = self.registry.get(line)
            if spec is None:
                self.stats.inc_adapter_failure()
                return None, self._fail_event(
                    line, label,
                    AdapterError("ADAPTER_NOT_CONFIGURED",
                                 f"产线 '{line}' 未在 adapters.json 注册 LoRA 权重"),
                    None,
                    swap_from=prev_line,
                )

            swap: dict[str, Any] = {
                "from_line": prev_line,
                "to_line": line,
                "phase": "probe",
                "started_at": time.time(),
                "unpack_chunk_bytes": weights_io.STREAM_CHUNK_BYTES,
            }
            self._swap = swap
            self._observe({"event": "swap_begin", **swap})

            # ---- Phase 1：流式预检（缺失/损坏/形状）；失败绝不触碰旧驻留 ----
            try:
                self._probe_candidate_locked(line, spec)
            except AdapterError as exc:
                self._swap = None
                self._observe({"event": "swap_failed", "to_line": line,
                               "phase": "probe", "code": exc.code,
                               "resident_kept": prev_line})
                self.stats.inc_adapter_failure()
                return None, self._fail_event(
                    line, label, exc, spec,
                    swap_from=prev_line, swap_phase="probe",
                    rollback="resident_untouched",
                )

            # ---- Phase 2a：腾空唯一槽位，释放旧 A/B 的最后一个强引用 ----
            swap["phase"] = "materialize"
            self._swap = swap
            self.slot_weight_bytes = 0
            self._resident = None
            # 关键：apply 栈帧里的 current 也必须释放，否则旧 Adapter 会作为
            # 局部变量与新权重解包窗口共存，破坏“至多一套完整 A/B”不变量。
            del current
            # probe 已完整校验新归档；指定的三类坏权重都在 Phase 1 被拦截，
            # 不会走到下面的解包。
            self._observe({"event": "slot_detached", "from_line": prev_line, "to_line": line})

            # ---- Phase 2b：固定块流式解包新一套 A/B（额外缓冲不随秩增长）----
            try:
                adapter = self._load_adapter_locked(line, spec)
            except AdapterError as exc:
                # 兜底：预检通过后的解包仍失败（如文件在两步之间被移走/内存异常）。
                # 尝试把上一套从其注册文件重新装回；装不回则显式空槽并如实上报。
                restored_line: Optional[str] = None
                if prev_line is not None:
                    prev_spec = self.registry.get(prev_line) or {}
                    try:
                        back = self._load_adapter_locked(prev_line, prev_spec)
                        self._resident = back
                        self.slot_weight_bytes = back.array_bytes()
                        restored_line = prev_line
                    except AdapterError:
                        self._resident = None
                        self.slot_weight_bytes = 0
                self._swap = None
                self._observe({"event": "swap_failed", "to_line": line,
                               "phase": "materialize", "code": exc.code,
                               "rollback": restored_line})
                self.stats.inc_adapter_failure()
                return None, self._fail_event(
                    line, label, exc, spec,
                    swap_from=prev_line, swap_phase="materialize",
                    rollback=("restored_previous" if restored_line else "slot_empty"),
                    rollback_line=restored_line,
                )

            # ---- Phase 3：原子提交唯一槽位，旧集合此刻已无引用、由 CPython 立即释放 ----
            self._resident = adapter
            self.slot_weight_bytes = adapter.array_bytes()
            self._swap = None
            self.stats.inc_adapter_load()
            if prev_line is not None and prev_line != line:
                self.stats.inc_swap()
            self._observe({"event": "swap_committed", "from_line": prev_line, "to_line": line,
                           "rank": adapter.rank, "array_bytes": adapter.array_bytes(),
                           "loader_report": self.last_load_report})

            delta = adapter.delta_logits(X)
            event.update(
                state="loaded",
                rank=adapter.rank,
                alpha=adapter.alpha,
                scale=adapter.scale,
                file=adapter.file,
                array_bytes=adapter.array_bytes(),
                swap_from=prev_line,
                swapped=prev_line is not None and prev_line != line,
                unpack_chunk_bytes=weights_io.STREAM_CHUNK_BYTES,
                load_report=self.last_load_report,
            )
            return delta, event


class InferenceService:
    """组装底模 + 单槽适配器管理器，提供文本/JSON 两种批处理入口。"""

    def __init__(self,
                 model_config_path: Path | str = MODEL_CONFIG_PATH,
                 registry_path: Path | str = REGISTRY_PATH,
                 weights_dir: Path | str = WEIGHTS_DIR) -> None:
        self.model_config_path = Path(model_config_path)
        self.registry_path = Path(registry_path)
        self.weights_dir = Path(weights_dir)

        self.model_cfg = json.loads(self.model_config_path.read_text(encoding="utf-8"))
        registry = json.loads(self.registry_path.read_text(encoding="utf-8"))
        self.dim = int(self.model_cfg["feature_dim"])
        self.base = BaseHead(self.model_cfg, self.weights_dir)
        self.stats = Stats()
        self.manager = AdapterManager(registry, self.weights_dir, self.model_cfg, self.stats)

    # ---- 结果构造 ----
    def _failed_row(self, seq: int, line: Optional[str], code: str, message: str,
                    event: Optional[dict[str, Any]] = None,
                    label: Optional[str] = None) -> dict[str, Any]:
        if label is None and line is not None:
            label = self.manager.registry.get(line, {}).get("label")
        row: dict[str, Any] = {
            "seq": seq,
            "line": line,
            "line_label": label,
            "ok": False,
            "predicted_index": None,
            "predicted": None,
            "predicted_zh": None,
            "score": None,
            "probs": None,
            "logits": None,
            "adapter": None,
            "error_code": code,
            "error": message,
        }
        if event is not None:
            row["adapter"] = {
                "line": event.get("line"),
                "rank": event.get("rank"),
                "file": event.get("file"),
                "load_state": event.get("state"),
                "error_code": event.get("error_code"),
            }
            if event.get("label"):
                row["line_label"] = event["label"]
        return row

    def _ok_row(self, seq: int, parsed: ParsedRow, z: np.ndarray,
                event: dict[str, Any]) -> dict[str, Any]:
        probs = softmax(z)
        pred = int(np.argmax(probs))
        return {
            "seq": seq,
            "line": parsed.line,
            "line_label": event.get("label"),
            "ok": True,
            "predicted_index": pred,
            "predicted": self.base.classes[pred],
            "predicted_zh": self.base.labels_zh[pred],
            "score": float(probs[pred]),
            "probs": [float(v) for v in probs],
            "logits": [float(v) for v in z],
            "adapter": {
                "line": event.get("line"),
                "rank": event.get("rank"),
                "alpha": event.get("alpha"),
                "scale": event.get("scale"),
                "file": event.get("file"),
                "load_state": event.get("state"),
            },
            "error_code": None,
            "error": None,
        }

    # ---- 核心批处理：parsed 已按原行序排列 ----
    def _run(self, parsed: list[ParsedRow], mode: str) -> dict[str, Any]:
        started = time.perf_counter()
        batch_id = uuid.uuid4().hex[:16]
        rows_out: list[dict[str, Any]] = [None] * len(parsed)  # type: ignore[list-item]
        events: list[dict[str, Any]] = []
        load_count = 0
        failure_count = 0

        valid: list[ParsedRow] = []
        for p in parsed:
            if p.features is None:
                rows_out[p.seq - 1] = self._failed_row(p.seq, p.line, p.error_code or "PARSE_ERROR",
                                                       p.error or "解析失败")
                failure_count += 1
            else:
                valid.append(p)

        base_forward_count = 0
        if valid:
            # ★ 本批唯一一次底模前向：把所有有效行堆成一个矩阵一次算完 ★
            X = np.stack([np.asarray(p.features, dtype=np.float64) for p in valid])
            base_logits = self.base.forward(X)
            self.stats.inc_base_forward()
            base_forward_count = 1

            # 按产线分组，保留各组在批中首次出现的顺序
            groups: OrderedDict[str, list[tuple[int, ParsedRow]]] = OrderedDict()
            for pos, p in enumerate(valid):
                groups.setdefault(p.line or "", []).append((pos, p))

            for line, items in groups.items():
                Xg = np.stack([np.asarray(p.features, dtype=np.float64) for _, p in items])
                delta, event = self.manager.apply(line, Xg)
                events.append(event)
                if event["state"] == "loaded":
                    load_count += 1
                if event["state"] == "failed":
                    failure_count += 1

                if delta is None:
                    for _, p in items:
                        rows_out[p.seq - 1] = self._failed_row(
                            p.seq, p.line, event.get("error_code", "ADAPTER_ERROR"),
                            event.get("error", "适配器处理失败"), event=event)
                else:
                    for j, (pos, p) in enumerate(items):
                        z = base_logits[pos] + delta[j]
                        rows_out[p.seq - 1] = self._ok_row(p.seq, p, z, event)

        ok_count = sum(1 for r in rows_out if r and r["ok"])
        total = len(parsed)
        self.stats.record_batch(total, ok_count, total - ok_count)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)

        resident = self.manager.snapshot()
        return {
            "batch_id": batch_id,
            "mode": mode,
            "feature_dim": self.dim,
            "num_classes": self.base.num_classes,
            "classes": self.base.classes,
            "class_labels_zh": self.base.labels_zh,
            "total_rows": total,
            "ok_rows": ok_count,
            "failed_rows": total - ok_count,
            "elapsed_ms": elapsed_ms,
            # 页面要展示的两个“本批”计数
            "base_forward_count": base_forward_count,
            "adapter_load_count": load_count,
            "adapter_load_failures": sum(1 for e in events if e["state"] == "failed"),
            "adapter_events": [
                {k: v for k, v in e.items() if k != "label"} | {"label": e.get("label")}
                for e in events
            ],
            "rows": rows_out,
            "counters": self.stats.snapshot(),
            "resident": resident,
        }

    def process_text(self, text: str) -> dict[str, Any]:
        from .parsing import parse_paste_text  # 避免循环导入观感问题
        parsed = parse_paste_text(text, self.dim)
        return self._run(parsed, mode="text")

    def process_rows(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        from .parsing import rows_from_json
        parsed = rows_from_json(rows, self.dim)
        return self._run(parsed, mode="json")

    def predict_single(self, line: str, features: list[float]) -> dict[str, Any]:
        """单跑参考路径：一行特征走完整模型，用于与批量结果逐行比对。"""
        x = np.asarray(features, dtype=np.float64)
        z0 = self.base.forward(x[None, :])[0]  # 单行也是一次底模前向
        delta, event = self.manager.apply(line, x[None, :])
        if delta is None:
            return {"ok": False, "error_code": event.get("error_code"),
                    "error": event.get("error"), "logits": None, "probs": None}
        z = z0 + delta[0]
        probs = softmax(z)
        pred = int(np.argmax(probs))
        return {
            "ok": True,
            "predicted_index": pred,
            "predicted": self.base.classes[pred],
            "score": float(probs[pred]),
            "probs": [float(v) for v in probs],
            "logits": [float(v) for v in z],
        }

    def state(self) -> dict[str, Any]:
        return {
            "service": "defect-lora-platform",
            "feature_dim": self.dim,
            "classes": self.base.classes,
            "class_labels_zh": self.base.labels_zh,
            "base_weight_file": self.base.file,
            "weights_dir": str(self.weights_dir),
            "registry_path": str(self.registry_path),
            "counters": self.stats.snapshot(),
            "resident": self.manager.snapshot(),
            "registry": self.manager.registry_view(),
        }
