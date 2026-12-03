"""NumPy 推理引擎。

模型结构（全部为固定/本地权重，无深度学习框架依赖）：

  共享底模（每条产线、每个批次共用一份）：
      z0 = X @ W0.T + b0                 # W0: (C, D) 固定线性分类头
  产线 LoRA 低秩增量（作用于同一分类头）：
      Δz = (alpha / r) * (X_l @ A.T) @ B.T
      A: (r, D), B: (C, r)               # r 为该适配器的秩
  最终 logits = z0[该行] + Δz[该行]，softmax 得类别概率。

关键并发/内存约束：
  * 每个提交批次只对“本批全部有效行堆叠后的 X”做一次底模前向（BaseHead.forward
    在一次 process 中恰好调用一次）；
  * AdapterManager 只有一个 _resident 槽位：任意时刻服务内存中至多保留一套 LoRA
    权重，换线即淘汰旧适配器；acquire/apply 在同一把 threading.Lock 内完成，
    两个并发批次也不会同时持有两套适配器；
  * 适配器缺失/损坏/形状不符时抛 AdapterError，由编排层只把该产线分组的行
    标记为失败，其他产线与底模结果不受影响。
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
from typing import Any, Optional

import numpy as np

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
    """单槽 LoRA 驻留管理器。

    内存不变量：self._resident 至多引用一个 Adapter；任何加载都在 self._lock
    保护下完成，因此并发批次也不可能让管理器同时保留两套 LoRA。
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

    # ---- 状态观测（供 /api/state 与并发测试） ----
    @property
    def resident_line(self) -> Optional[str]:
        with self._lock:
            return self._resident.line if self._resident is not None else None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            a = self._resident
            return {
                "lora_resident_slots": 1,
                "resident_line": a.line if a is not None else None,
                "resident_rank": a.rank if a is not None else None,
                "resident_file": a.file if a is not None else None,
                "resident_array_bytes": a.array_bytes() if a is not None else 0,
            }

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

    def _load_adapter_locked(self, line: str, spec: dict[str, Any]) -> Adapter:
        """调用方必须持有 self._lock。"""
        path = self._resolve_path(spec, line)
        if not path.exists():
            raise AdapterError(
                "ADAPTER_NOT_FOUND",
                f"产线 '{line}' 的 LoRA 权重文件读不到：{path} 不存在",
            )
        try:
            data = np.load(path, allow_pickle=False)
            A = np.asarray(data["A"], dtype=np.float64)
            B = np.asarray(data["B"], dtype=np.float64)
        except (OSError, zipfile.BadZipFile, KeyError, ValueError) as exc:
            raise AdapterError(
                "ADAPTER_UNREADABLE",
                f"产线 '{line}' 的权重文件无法读取/不是合法 NumPy 权重（{path.name}）：{exc}",
            ) from exc

        if A.ndim != 2 or B.ndim != 2:
            raise AdapterError(
                "ADAPTER_SHAPE",
                f"产线 '{line}' 权重形状错误：A/B 必须都是二维数组，"
                f"实际 A.ndim={A.ndim}, B.ndim={B.ndim}（文件 {path.name}）",
            )
        rank_a, dim_a = A.shape
        classes_b, rank_b = B.shape
        problems: list[str] = []
        if dim_a != self.dim:
            problems.append(f"A.shape[1]={dim_a} 与特征维度 {self.dim} 不符")
        if classes_b != self.num_classes:
            problems.append(f"B.shape[0]={classes_b} 与类别数 {self.num_classes} 不符")
        if rank_a != rank_b:
            problems.append(f"A.shape[0]={rank_a} 与 B.shape[1]={rank_b} 秩不一致")
        if problems:
            raise AdapterError(
                "ADAPTER_SHAPE",
                f"产线 '{line}' 的 LoRA 形状校验失败（{path.name}）：" + "；".join(problems),
            )

        alpha = float(np.asarray(data["alpha"]).item()) if "alpha" in data else 1.0
        if not np.isfinite(alpha) or alpha == 0.0:
            raise AdapterError("ADAPTER_SHAPE", f"产线 '{line}' 的 alpha 非法: {alpha}")
        return Adapter(
            line=line, file=path.name, rank=rank_a, A=A, B=B,
            alpha=alpha, scale=alpha / rank_a, label=spec.get("label"),
        )

    def apply(self, line: str, X: np.ndarray) -> tuple[Optional[np.ndarray], dict[str, Any]]:
        """对某产线分组计算 LoRA 增量。

        返回 (delta_logits, event)。适配器任何问题都转成 event["state"]=="failed"，
        不抛出，便于编排层做行级隔离。全程持锁：加载/驻留/计算串行，保证单槽不变量。
        """
        event: dict[str, Any] = {"line": line, "label": self.registry.get(line, {}).get("label")}
        with self._lock:
            if self._resident is not None and self._resident.line == line:
                adapter = self._resident
                state = "resident_hit"
                self.stats.inc_resident_hit()
            else:
                spec = self.registry.get(line)
                if spec is None:
                    self.stats.inc_adapter_failure()
                    event.update(state="failed", error_code="ADAPTER_NOT_CONFIGURED",
                                 error=f"产线 '{line}' 未在 adapters.json 注册 LoRA 权重")
                    return None, event
                try:
                    adapter = self._load_adapter_locked(line, spec)
                except AdapterError as exc:
                    self.stats.inc_adapter_failure()
                    event.update(state="failed", error_code=exc.code, error=exc.message,
                                 file=spec.get("file"))
                    return None, event
                # 单槽替换：旧适配器在此失去唯一引用并被释放
                self._resident = adapter
                state = "loaded"
                self.stats.inc_adapter_load()

            delta = adapter.delta_logits(X)
            event.update(
                state=state,
                rank=adapter.rank,
                alpha=adapter.alpha,
                scale=adapter.scale,
                file=adapter.file,
                array_bytes=adapter.array_bytes(),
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
