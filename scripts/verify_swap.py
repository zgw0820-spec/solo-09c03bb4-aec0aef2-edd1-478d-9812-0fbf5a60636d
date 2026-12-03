#!/usr/bin/env python3
"""换入修复专项核对：两阶段换入 / 坏权重行级隔离 / 旧源文件移走后的命中 /
切换中的权重占用实测 / 真实 uvicorn HTTP 端到端。

运行：
  python3 scripts/verify_swap.py                 # 全量（含临时 uvicorn，端口 8767）
  python3 scripts/verify_swap.py --mem-probe ROOT RANK   # 内存占用探针子进程模式

只依赖 NumPy + 标准库（HTTP 用 urllib）。结果打印并写入 reports/swap-fix-verify.txt。
退出码：全部通过为 0，否则为 1。

与 scripts/verify.py（73 项既有契约）互补：本脚本专门验证本次“换入过程”修复。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import weakref
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import weights_io  # noqa: E402
from app.engine import Adapter, InferenceService  # noqa: E402

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)
REPORT_PATH = REPORT_DIR / "swap-fix-verify.txt"
SERVER_LOG = REPORT_DIR / "swap-uvicorn.log"
HTTP_PORT = int(os.environ.get("SWAP_VERIFY_PORT", "8767"))

D = 16
C = 4
RANK_BIG = 20000
CHUNK = weights_io.STREAM_CHUNK_BYTES

BUF: list[str] = []
PASS = 0
FAIL = 0


def out(msg: str = "") -> None:
    print(msg)
    BUF.append(msg)


def check(name: str, cond: bool, detail: str = "") -> bool:
    global PASS, FAIL
    if cond:
        PASS += 1
        out(f"  [PASS] {name}" + (f" — {detail}" if detail else ""))
    else:
        FAIL += 1
        out(f"  [FAIL] {name}" + (f" — {detail}" if detail else ""))
    return bool(cond)


def section(title: str) -> None:
    out("")
    out("=" * 78)
    out(title)
    out("=" * 78)


# ---------------------------------------------------------------- 工具
def make_weight(path: Path, rng: np.random.Generator, rank: int, alpha: float,
                bad_rank: int | None = None) -> None:
    """按仓库约定写一套 NPZ（键 A/B/alpha/rank/line）。bad_rank 制造秩不一致。"""
    r_b = bad_rank if bad_rank is not None else rank
    A = rng.normal(0.0, 0.25, size=(rank, D)).astype(np.float64)
    B = rng.normal(0.0, 0.25, size=(C, r_b)).astype(np.float64)
    np.savez(path, A=A, B=B, alpha=np.float64(alpha),
             rank=np.int64(rank), line=np.array(path.stem))


def build_root(base_src: Path, *, with_big: bool = False) -> Path:
    """构造一个临时交付根：weights/ + config/（+ 由调用方写 registry）。"""
    root = Path(tempfile.mkdtemp(prefix="lora-swap-verify-"))
    wdir = root / "weights"
    cdir = root / "config"
    wdir.mkdir(parents=True)
    cdir.mkdir(parents=True)
    shutil.copy2(base_src, wdir / "base_head.npz")
    model_cfg = json.loads((ROOT / "config" / "model_config.json").read_text(encoding="utf-8"))
    (cdir / "model_config.json").write_text(
        json.dumps(model_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    rng = np.random.default_rng(20261203 + len(list(root.parts)))
    make_weight(wdir / "old_r2.npz", rng, rank=2, alpha=2.0)
    make_weight(wdir / "ok_r8.npz", rng, rank=8, alpha=8.0)
    make_weight(wdir / "shapebad.npz", rng, rank=2, alpha=2.0, bad_rank=3)
    (wdir / "corrupt.npz").write_bytes(b"NOT-A-NPZ-FILE\x00\x01\x02 corrupted payload")
    if with_big:
        make_weight(wdir / "big_r20000.npz", rng, rank=RANK_BIG, alpha=float(RANK_BIG))
    registry = {"version": 1, "lines": {
        "OLD-LINE": {"file": "old_r2.npz", "label": "临时原线 r2"},
        "SWAP-OK": {"file": "ok_r8.npz", "label": "临时换入线 r8"},
        "SHAPE-LINE": {"file": "shapebad.npz", "label": "形状坏权重"},
        "CORRUPT-LINE": {"file": "corrupt.npz", "label": "损坏归档"},
        "MISS-LINE": {"file": "does_not_exist.npz", "label": "缺失文件"},
    }}
    if with_big:
        registry["lines"]["BIG-LINE"] = {"file": "big_r20000.npz", "label": f"大秩 r{RANK_BIG}"}
    (cdir / "adapters.json").write_text(
        json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    return root


def gold_logits(root: Path, line: str, x: np.ndarray) -> np.ndarray:
    cfg = json.loads((root / "config" / "model_config.json").read_text(encoding="utf-8"))
    reg = json.loads((root / "config" / "adapters.json").read_text(encoding="utf-8"))["lines"]
    base = np.load(root / "weights" / cfg["base_weight_file"])
    W0, b0 = base["W"].astype(np.float64), base["b"].astype(np.float64)
    spec = reg[line]
    d = np.load(root / "weights" / spec["file"], allow_pickle=False)
    A = np.asarray(d["A"], dtype=np.float64)
    B = np.asarray(d["B"], dtype=np.float64)
    alpha = float(np.asarray(d["alpha"]).item())
    r = A.shape[0]
    return x @ W0.T + b0 + (alpha / r) * ((x @ A.T) @ B.T)


def http_request(method: str, url: str, payload: dict | None = None, timeout: int = 120):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Content-Type": "application/json"} if data is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw


def wait_health(base: str, timeout_s: float = 45.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            status, body = http_request("GET", base + "/api/health", timeout=3)
            if status == 200 and body.get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def rss_kb() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return 0


# ---------------------------------------------------------------- 探针子进程
def mem_probe_main(root: str, rank: int) -> int:
    """在独立进程里实测 OLD(r2) -> BIG(大秩) 切换窗口的权重占用。输出一行 JSON。"""
    root_p = Path(root)
    svc = InferenceService(
        model_config_path=root_p / "config" / "model_config.json",
        registry_path=root_p / "config" / "adapters.json",
        weights_dir=root_p / "weights",
    )
    mgr = svc.manager
    rng = np.random.default_rng(777)
    x_old = rng.normal(size=D)
    x_big = rng.normal(size=D)

    r0 = svc.process_rows([{"line": "OLD-LINE", "features": x_old.tolist()}])
    assert r0["rows"][0]["ok"], r0["rows"][0].get("error")
    old_adapter = mgr._resident
    old_bytes = old_adapter.array_bytes()
    w_old = weakref.ref(old_adapter)
    del old_adapter

    events: list[dict[str, Any]] = []
    mgr.observer = lambda ev: events.append(ev)  # noqa: E731

    samples: list[dict[str, Any]] = []
    stop = threading.Event()

    def sampler() -> None:
        while not stop.is_set():
            st = mgr.swap_status()
            gc_bytes = 0
            adapter_count = 0
            for o in __import__("gc").get_objects():
                if isinstance(o, Adapter):
                    adapter_count += 1
                    gc_bytes += o.array_bytes()
            samples.append({
                "t": time.perf_counter(),
                "rss_kb": rss_kb(),
                "slot_bytes": int(st["slot_weight_bytes"]),
                "swap_active": bool(st["swap_active"]),
                "phase": (st["swap"] or {}).get("phase"),
                "gc_adapter_bytes": int(gc_bytes),
                "gc_adapter_count": adapter_count,
            })
            time.sleep(0.0005)

    orig_reader = weights_io.read_lora_weights

    def spy_reader(path):  # 放大 materialize 前的 detach 窗口，便于采样
        if "big_" in str(path):
            time.sleep(0.03)
        return orig_reader(path)

    weights_io.read_lora_weights = spy_reader  # type: ignore[assignment]
    st_th = threading.Thread(target=sampler, daemon=True)
    rss_before = rss_kb()
    st_th.start()
    t0 = time.perf_counter()
    res = svc.process_rows([{"line": "BIG-LINE", "features": x_big.tolist()}])
    wall = time.perf_counter() - t0
    stop.set()
    st_th.join(timeout=5)
    weights_io.read_lora_weights = orig_reader  # type: ignore[assignment]
    mgr.observer = None
    import gc
    gc.collect()
    time.sleep(0.02)

    # 主流程补一个“提交后终态”采样：采样线程可能恰好在 commit 前完成最后一轮，
    # 峰值统计必须把确定的终态槽位计入，避免断言依赖调度时序。
    tail_gc_bytes = 0
    tail_adapter_count = 0
    for o in gc.get_objects():
        if isinstance(o, Adapter):
            tail_adapter_count += 1
            tail_gc_bytes += o.array_bytes()
    samples.append({
        "t": time.perf_counter(), "rss_kb": rss_kb(),
        "slot_bytes": int(mgr.slot_weight_bytes),
        "swap_active": False, "phase": None,
        "gc_adapter_bytes": int(tail_gc_bytes),
        "gc_adapter_count": tail_adapter_count,
        "tail": True,
    })

    row = res["rows"][0]
    z_gold = gold_logits(root_p, "BIG-LINE", x_big)
    dz = float(np.max(np.abs(np.asarray(row["logits"]) - z_gold))) if row["ok"] else -1.0
    big_bytes = mgr._resident.array_bytes() if mgr._resident is not None else 0
    phases = [e.get("event") for e in events]
    phase_pairs = [(e.get("event"), e.get("phase"), e.get("from_line"), e.get("to_line"),
                    e.get("code"), e.get("rollback")) for e in events]
    saw_detached_zero = any(
        s["swap_active"] and s["phase"] == "materialize" and s["slot_bytes"] == 0
        for s in samples)
    out_json = {
        "rank": rank,
        "chunk_bytes": CHUNK,
        "old_line": "OLD-LINE",
        "old_bytes": old_bytes,
        "big_bytes": big_bytes,
        "expected_big_bytes": rank * D * 8 + C * rank * 8,
        "rss_before_kb": rss_before,
        "rss_peak_kb": max(s["rss_kb"] for s in samples),
        "rss_after_kb": rss_kb(),
        "max_slot_bytes_sampled": max(s["slot_bytes"] for s in samples),
        "max_gc_adapter_bytes_sampled": max(s["gc_adapter_bytes"] for s in samples),
        "max_gc_adapter_count_sampled": max(s["gc_adapter_count"] for s in samples),
        "saw_detached_zero_window": saw_detached_zero,
        "phases": phase_pairs,
        "old_weakref_dead_after_switch": w_old() is None,
        "row_ok": bool(row["ok"]),
        "gold_max_abs_diff": dz,
        "wall_ms": round(wall * 1000, 2),
        "final_resident": mgr.resident_line,
        "snapshot": mgr.snapshot(),
        "sample_count": len(samples),
    }
    print("MEMPROBE_JSON " + json.dumps(out_json, ensure_ascii=False))
    return 0 if row["ok"] and dz < 1e-9 else 1


# ---------------------------------------------------------------- 功能段
def section_reader_invariants(root: Path) -> None:
    section("A. 流式解包器：NPZ 兼容 / 与 np.load 逐位一致 / 块缓冲固定不随秩增长")
    for line, fname, rank in [("OLD-LINE", "old_r2.npz", 2),
                              ("SWAP-OK", "ok_r8.npz", 8),
                              ("BIG-LINE", "big_r20000.npz", RANK_BIG)]:
        p = root / "weights" / fname
        probe = weights_io.probe_lora_archive(p)
        w = weights_io.read_lora_weights(p)
        ref = np.load(p, allow_pickle=False)
        a_ref = np.asarray(ref["A"], dtype=np.float64)
        b_ref = np.asarray(ref["B"], dtype=np.float64)
        check(f"{line} 预检形状 A={probe.a_shape} B={probe.b_shape}",
              probe.a_shape == (rank, D) and probe.b_shape == (C, rank),
              f"{probe.a_shape}/{probe.b_shape} alpha={probe.alpha}")
        check(f"{line} 流式解包与 np.load 逐位一致",
              np.array_equal(w.A, a_ref) and np.array_equal(w.B, b_ref)
              and w.A.dtype == np.float64 and w.B.dtype == np.float64)
        rep = w.report.to_dict()
        check(f"{line} 解包块固定 {CHUNK}B 且与秩无关",
              rep["stream_chunk_bytes"] == CHUNK and rep["stream_chunk_elements"] == CHUNK // 8,
              json.dumps(rep, ensure_ascii=False))
        expect_bytes = rank * D * 8 + C * rank * 8
        check(f"{line} 规范 A/B 字节数 = 一套权重 {expect_bytes}B",
              rep["canonical_ab_bytes"] == expect_bytes == w.A.nbytes + w.B.nbytes,
              f"canonical={rep['canonical_ab_bytes']}")
        out(f"    {line}: rank={rank} 一套 A/B={expect_bytes/1024:.1f} KiB；"
            f"读块={rep['stream_chunk_bytes']}B（chunks A={rep['chunks_a']}, B={rep['chunks_b']}）")

    for fname, kind in [("corrupt.npz", "unreadable"), ("does_not_exist.npz", "not_found")]:
        try:
            weights_io.probe_lora_archive(root / "weights" / fname)
            check(f"坏归档 {fname} 被拒绝", False, "未抛异常")
        except weights_io.WeightArchiveError as exc:
            check(f"坏归档 {fname} -> WeightArchiveError({exc.kind})", exc.kind == kind, exc.message[:90])


def section_failure_and_move_away(root: Path) -> None:
    section("B. 换入失败三态 + 旧源文件移走后原产线仍命中旧权重、原分数")
    svc = InferenceService(
        model_config_path=root / "config" / "model_config.json",
        registry_path=root / "config" / "adapters.json",
        weights_dir=root / "weights",
    )
    rng = np.random.default_rng(4242)
    x_old = rng.normal(size=D)
    x_miss = rng.normal(size=D)
    x_corrupt = rng.normal(size=D)
    x_shape = rng.normal(size=D)

    first = svc.process_rows([{"line": "OLD-LINE", "features": x_old.tolist()}])
    check("首次 OLD-LINE 加载成功", first["rows"][0]["ok"], first["rows"][0].get("error"))
    z_gold_old = gold_logits(root, "OLD-LINE", x_old)
    dz0 = float(np.max(np.abs(np.asarray(first["rows"][0]["logits"]) - z_gold_old)))
    check("首次 OLD 分数与磁盘 gold 一致", dz0 < 1e-9, f"Δ={dz0:.2e}")
    loads_before = svc.stats.snapshot()["adapter_loads_total"]
    hits_before = svc.stats.snapshot()["adapter_resident_hits_total"]

    # 关键前置：把原权重源文件移走（模拟运维替换/清理）
    moved = root / "weights" / "old_r2.npz"
    moved_to = root / "weights" / "old_r2.npz.moved"
    moved.rename(moved_to)
    check("旧权重源文件已移走", not moved.exists() and moved_to.exists())

    # 同批：OLD（应驻留命中）+ 三种坏换入目标 + 再来一行 OLD
    rows = [
        {"line": "OLD-LINE", "features": x_old.tolist()},
        {"line": "MISS-LINE", "features": x_miss.tolist()},
        {"line": "CORRUPT-LINE", "features": x_corrupt.tolist()},
        {"line": "SHAPE-LINE", "features": x_shape.tolist()},
        {"line": "OLD-LINE", "features": x_old.tolist()},
    ]
    res = svc.process_rows(rows)
    by_seq = {r["seq"]: r for r in res["rows"]}
    check("混合批 5 行全部有终态", len(res["rows"]) == 5)
    check("#1 OLD-LINE 在坏换入同批仍成功且分数=原 gold",
          by_seq[1]["ok"] and np.max(np.abs(np.asarray(by_seq[1]["logits"]) - z_gold_old)) < 1e-9,
          f"ok={by_seq[1]['ok']} Δ={np.max(np.abs(np.asarray(by_seq[1].get('logits') or [0]) - z_gold_old)):.2e}")
    check("#2 MISS-LINE -> ADAPTER_NOT_FOUND 且仅该行失败",
          (not by_seq[2]["ok"]) and by_seq[2]["error_code"] == "ADAPTER_NOT_FOUND",
          by_seq[2].get("error", ""))
    check("#3 CORRUPT-LINE -> ADAPTER_UNREADABLE 且仅该行失败",
          (not by_seq[3]["ok"]) and by_seq[3]["error_code"] == "ADAPTER_UNREADABLE",
          by_seq[3].get("error", ""))
    check("#4 SHAPE-LINE -> ADAPTER_SHAPE 且仅该行失败",
          (not by_seq[4]["ok"]) and by_seq[4]["error_code"] == "ADAPTER_SHAPE",
          by_seq[4].get("error", ""))
    check("#5 OLD-LINE 再次提交仍成功、分数与移走前完全一致",
          by_seq[5]["ok"] and np.max(np.abs(np.asarray(by_seq[5]["logits"]) - z_gold_old)) < 1e-9,
          f"Δ={np.max(np.abs(np.asarray(by_seq[5]['logits']) - z_gold_old)):.2e}")

    events = {e["line"]: e for e in res["adapter_events"]}
    for bad in ("MISS-LINE", "CORRUPT-LINE", "SHAPE-LINE"):
        e = events[bad]
        check(f"事件 {bad} 记录 swap_from=OLD-LINE 且 rollback=resident_untouched",
              e.get("state") == "failed" and e.get("swap_from") == "OLD-LINE"
              and e.get("rollback") == "resident_untouched" and e.get("swap_phase") == "probe",
              json.dumps({k: e.get(k) for k in ("state", "error_code", "swap_from", "swap_phase", "rollback")},
                         ensure_ascii=False))
    snap = svc.manager.snapshot()
    check("三次坏换入后唯一驻留仍是 OLD-LINE（旧权重未被污染/淘汰）",
          snap["resident_line"] == "OLD-LINE" and snap["lora_resident_slots"] == 1
          and snap["swap"] is None, str({k: snap[k] for k in ("resident_line", "resident_file", "swap")}))
    check("驻留的 OLD 仍是移走前那套 A/B（字节数 320）",
          snap["resident_array_bytes"] == 2 * D * 8 + C * 2 * 8 == 320,
          f"bytes={snap['resident_array_bytes']}")

    # 再单独提交一次 OLD：必须是 resident_hit，且不触发任何磁盘加载
    before = svc.stats.snapshot()
    single = svc.process_rows([{"line": "OLD-LINE", "features": x_old.tolist()}])
    after = svc.stats.snapshot()
    r1 = single["rows"][0]
    check("源文件移走后 OLD 单批 -> load_state=resident_hit",
          r1["ok"] and r1["adapter"]["load_state"] == "resident_hit",
          str(r1.get("adapter")))
    check("源文件移走后 OLD 分数仍等于原权重 gold",
          r1["ok"] and np.max(np.abs(np.asarray(r1["logits"]) - z_gold_old)) < 1e-9)
    check("命中驻留未读盘：adapter_loads_total 不增、resident_hits_total +1",
          after["adapter_loads_total"] == before["adapter_loads_total"]
          and after["adapter_resident_hits_total"] == before["adapter_resident_hits_total"] + 1,
          f"loads {before['adapter_loads_total']}->{after['adapter_loads_total']}, "
          f"hits {before['adapter_resident_hits_total']}->{after['adapter_resident_hits_total']}")
    pred = svc.predict_single("OLD-LINE", x_old.tolist())
    check("predict_single 单行路径同样命中旧权重且概率一致",
          pred["ok"] and np.max(np.abs(np.asarray(pred["probs"]) -
                                      __import__("app.engine", fromlist=["softmax"]).softmax(z_gold_old))) < 1e-12)


def section_normal_switch_inprocess(root: Path) -> None:
    section("C. 正常换线 OLD(r2) -> SWAP-OK(r8)：分数 gold、事件含换线箭头、计数")
    svc = InferenceService(
        model_config_path=root / "config" / "model_config.json",
        registry_path=root / "config" / "adapters.json",
        weights_dir=root / "weights",
    )
    rng = np.random.default_rng(77)
    x_old = rng.normal(size=D)
    x_new = rng.normal(size=D)
    svc.process_rows([{"line": "OLD-LINE", "features": x_old.tolist()}])
    res = svc.process_rows([{"line": "SWAP-OK", "features": x_new.tolist()}])
    r = res["rows"][0]
    z_gold = gold_logits(root, "SWAP-OK", x_new)
    dz = float(np.max(np.abs(np.asarray(r["logits"]) - z_gold)))
    check("SWAP-OK 换入成功且分数与磁盘 gold 一致", r["ok"] and dz < 1e-9, f"Δ={dz:.2e} pred={r.get('predicted_zh')}")
    ev = next(e for e in res["adapter_events"] if e["line"] == "SWAP-OK")
    check("事件 state=loaded 且 swap_from=OLD-LINE、swapped=true",
          ev["state"] == "loaded" and ev.get("swap_from") == "OLD-LINE" and ev.get("swapped") is True
          and ev["rank"] == 8, json.dumps({k: ev.get(k) for k in ("state", "rank", "swap_from", "swapped")},
                                          ensure_ascii=False))
    snap = svc.manager.snapshot()
    check("换入后驻留=SWAP-OK r8，槽位 1/1，swap 遥测已清空",
          snap["resident_line"] == "SWAP-OK" and snap["resident_rank"] == 8 and snap["swap"] is None
          and snap["max_complete_weight_sets"] == 1, str(snap))
    check("累计换线计数 adapter_swaps_total >= 1",
          svc.stats.snapshot()["adapter_swaps_total"] >= 1,
          str(svc.stats.snapshot()))
    # 再切回 OLD（文件在 B 根里存在；注意 B 根是独立临时根，未移走文件）
    res2 = svc.process_rows([{"line": "OLD-LINE", "features": x_old.tolist()}])
    check("切回 OLD-LINE 重新加载成功且分数一致",
          res2["rows"][0]["ok"]
          and np.max(np.abs(np.asarray(res2["rows"][0]["logits"]) - gold_logits(root, "OLD-LINE", x_old))) < 1e-9)
    check("切回后驻留=OLD-LINE", svc.manager.resident_line == "OLD-LINE")


def section_memory_probe(mem_root: Path) -> dict[str, Any]:
    section(f"D. 切换中的权重占用实测（独立探针进程，OLD r2 -> BIG r{RANK_BIG} ≈ "
            f"{(RANK_BIG * D * 8 + C * RANK_BIG * 8) / 1024 / 1024:.2f} MiB/套）")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_swap.py"),
         "--mem-probe", str(mem_root), str(RANK_BIG)],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=180,
    )
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("MEMPROBE_JSON ")), None)
    if line is None:
        out("  探针进程未输出 JSON；stdout 尾部：")
        out(proc.stdout[-2000:])
        out("  stderr 尾部：")
        out(proc.stderr[-2000:])
        check("内存探针进程运行并输出测量 JSON", False, f"rc={proc.returncode}")
        return {}
    m = json.loads(line[len("MEMPROBE_JSON "):])
    out("  探针实测数据：")
    for k in ("old_bytes", "big_bytes", "expected_big_bytes", "rss_before_kb",
              "rss_peak_kb", "rss_after_kb", "max_slot_bytes_sampled",
              "max_gc_adapter_bytes_sampled", "max_gc_adapter_count_sampled",
              "saw_detached_zero_window", "old_weakref_dead_after_switch",
              "row_ok", "gold_max_abs_diff", "wall_ms", "sample_count", "final_resident"):
        out(f"    {k} = {m.get(k)}")
    out("    换入阶段事件序列：")
    for p in m.get("phases", []):
        out(f"      {p}")

    check("大秩换入行成功且分数与 gold 一致", m["row_ok"] and m["gold_max_abs_diff"] < 1e-9,
          f"Δ={m['gold_max_abs_diff']:.2e}")
    check("新一套 A/B 字节数随秩线性且与报告一致",
          m["big_bytes"] == m["expected_big_bytes"] == RANK_BIG * D * 8 + C * RANK_BIG * 8,
          f"big={m['big_bytes']} expected={m['expected_big_bytes']}")
    check("采样到 detach 后、解包前的空槽窗口（slot_weight_bytes=0, phase=materialize）",
          m["saw_detached_zero_window"], "证明旧槽先腾空、新权重后分配")
    check("采样期间槽位记账字节峰值 = 新一套大小（从未出现 old+new 两套之和）",
          m["max_slot_bytes_sampled"] == m["big_bytes"],
          f"max_slot={m['max_slot_bytes_sampled']} big={m['big_bytes']} "
          f"old={m['old_bytes']}；若为旧实现应为 {m['old_bytes'] + m['big_bytes']}")
    check("gc 扫描到的 Adapter 权重字节峰值 <= 新一套 + 64KiB（无第二套完整 A/B 残留）",
          m["max_gc_adapter_bytes_sampled"] <= m["big_bytes"] + CHUNK,
          f"gc_peak={m['max_gc_adapter_bytes_sampled']}")
    check("gc 同时存在的 Adapter 实例峰值 <= 1",
          m["max_gc_adapter_count_sampled"] <= 1,
          f"max_count={m['max_gc_adapter_count_sampled']}")
    check("换入完成后旧 Adapter 弱引用已失效（管理器/栈帧均无残留引用）",
          m["old_weakref_dead_after_switch"] is True)
    rss_growth_kb = m["rss_peak_kb"] - m["rss_before_kb"]
    budget_kb = m["big_bytes"] / 1024 + 8 * 1024  # 一套新权重 + 8MiB 运行时余量
    check("切换中 RSS 峰值增量 <= 一套新权重 + 8MiB 余量",
          rss_growth_kb <= budget_kb,
          f"RSS {m['rss_before_kb']}->{m['rss_peak_kb']} kB (Δ={rss_growth_kb} kB)，预算 {budget_kb:.0f} kB")
    check("解包块大小恒为 64KiB（不随 r=20000 增长）", m["chunk_bytes"] == CHUNK)
    check("阶段序列完整：begin -> slot_detached -> committed",
          [p[0] for p in m["phases"]] == ["swap_begin", "slot_detached", "swap_committed"],
          str([p[0] for p in m["phases"]]))
    (REPORT_DIR / "swap-mem-probe.json").write_text(
        json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    return m


def section_http(root: Path) -> None:
    section(f"E. 真实 uvicorn + HTTP 端到端（临时根，端口 {HTTP_PORT}）：网页同一套接口")
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
        "PYTHONUNBUFFERED": "1",
        "WEIGHTS_DIR": str(root / "weights"),
        "CONFIG_DIR": str(root / "config"),
        "REGISTRY_PATH": str(root / "config" / "adapters.json"),
        "MODEL_CONFIG_PATH": str(root / "config" / "model_config.json"),
        "EXAMPLE_FILE": str(ROOT / "examples" / "mixed_batch.txt"),
        "HOST": "127.0.0.1",
        "PORT": str(HTTP_PORT),
    })
    log_f = open(SERVER_LOG, "wb")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app",
         "--host", "127.0.0.1", "--port", str(HTTP_PORT), "--log-level", "info"],
        cwd=str(ROOT), env=env, stdout=log_f, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{HTTP_PORT}"
    try:
        if not wait_health(base):
            check("临时 uvicorn 健康检查", False, f"见 {SERVER_LOG}")
            out(Path(SERVER_LOG).read_text(errors="replace")[-3000:])
            return
        out(f"  临时 uvicorn 就绪 pid={proc.pid}")

        status, html = http_request("GET", base + "/")
        check("GET / 返回页面且含换入说明", status == 200 and "原子换入" in html, f"status={status}")
        status, ss = http_request("GET", base + "/api/swap-status")
        check("GET /api/swap-status 200 且含遥测字段",
              status == 200 and ss.get("swap_active") is False and "unpack_chunk_bytes" in ss, str(ss)[:200])

        rng = np.random.default_rng(909)
        x_old = rng.normal(size=D)
        status, r1 = http_request("POST", base + "/api/predict",
                                  {"rows": [{"line": "OLD-LINE", "features": x_old.tolist()}]})
        z_gold = gold_logits(root, "OLD-LINE", x_old)
        check("HTTP OLD-LINE 首跑 200 成功且分数=gold",
              status == 200 and r1["rows"][0]["ok"]
              and np.max(np.abs(np.asarray(r1["rows"][0]["logits"]) - z_gold)) < 1e-9,
              f"status={status}")

        # 先把旧权重源文件移走，再发起含坏换入目标的批次（完整复现题设场景）
        moved = root / "weights" / "old_r2.npz"
        moved.rename(root / "weights" / "old_r2.npz.moved")
        check("HTTP 测试根内旧源文件已移走", not moved.exists())

        # 坏换入三态与 OLD 同批：OLD 必须走驻留命中，三种坏换入各自失败
        xs = [rng.normal(size=D) for _ in range(3)]
        text = "\n".join([
            f"OLD-LINE," + ",".join(f"{v:.17g}" for v in x_old),
            f"MISS-LINE," + ",".join(f"{v:.17g}" for v in xs[0]),
            f"CORRUPT-LINE," + ",".join(f"{v:.17g}" for v in xs[1]),
            f"SHAPE-LINE," + ",".join(f"{v:.17g}" for v in xs[2]),
        ])
        status, res = http_request("POST", base + "/api/predict/text", {"text": text})
        codes = {r["seq"]: (r["ok"], r["error_code"]) for r in res.get("rows", [])}
        check("HTTP 同批：OLD 成功，三种坏换入分别失败且行号正确",
              status == 200 and codes.get(1) == (True, None)
              and codes.get(2) == (False, "ADAPTER_NOT_FOUND")
              and codes.get(3) == (False, "ADAPTER_UNREADABLE")
              and codes.get(4) == (False, "ADAPTER_SHAPE"),
              str(codes))
        check("HTTP 坏换入后响应 resident 仍为 OLD-LINE",
              res.get("resident", {}).get("resident_line") == "OLD-LINE",
              str(res.get("resident")))

        status, r2 = http_request("POST", base + "/api/predict",
                                  {"rows": [{"line": "OLD-LINE", "features": x_old.tolist()}]})
        row = r2.get("rows", [{}])[0]
        check("源文件移走后 HTTP 再提交 OLD 仍成功、load_state=resident_hit、分数不变",
              status == 200 and row.get("ok") and row.get("adapter", {}).get("load_state") == "resident_hit"
              and np.max(np.abs(np.asarray(row.get("logits") or [0]) - z_gold)) < 1e-9,
              f"status={status} adapter={row.get('adapter')} err={row.get('error')}")
        status, ss2 = http_request("GET", base + "/api/swap-status")
        check("/api/swap-status 显示驻留 OLD 且无活动换入",
              status == 200 and ss2.get("resident_line") == "OLD-LINE" and ss2.get("swap_active") is False,
              str(ss2)[:200])

        # 正常换线到 SWAP-OK（新文件完好），核对事件箭头与 gold
        x_new = rng.normal(size=D)
        status, r3 = http_request("POST", base + "/api/predict",
                                  {"rows": [{"line": "SWAP-OK", "features": x_new.tolist()}]})
        row3 = r3.get("rows", [{}])[0]
        z_new = gold_logits(root, "SWAP-OK", x_new)
        ev3 = {e["line"]: e for e in r3.get("adapter_events", [])}
        check("HTTP 正常换入 SWAP-OK 成功且分数=gold",
              status == 200 and row3.get("ok")
              and np.max(np.abs(np.asarray(row3.get("logits") or [0]) - z_new)) < 1e-9,
              f"status={status} err={row3.get('error')}")
        check("HTTP 换入事件带 swap_from=OLD-LINE",
              ev3.get("SWAP-OK", {}).get("state") == "loaded"
              and ev3["SWAP-OK"].get("swap_from") == "OLD-LINE",
              json.dumps(ev3.get("SWAP-OK"), ensure_ascii=False))
        status, state = http_request("GET", base + "/api/state")
        check("/api/state 驻留 SWAP-OK、槽位 1、含新计数与块缓冲字段",
              status == 200 and state["resident"]["resident_line"] == "SWAP-OK"
              and state["resident"]["lora_resident_slots"] == 1
              and state["resident"]["unpack_chunk_bytes"] == CHUNK
              and "adapter_swaps_total" in state["counters"],
              str(state.get("resident"))[:220])
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        log_f.close()


def main() -> int:
    if len(sys.argv) >= 3 and sys.argv[1] == "--mem-probe":
        return mem_probe_main(sys.argv[2], int(sys.argv[3]))

    out(f"换入修复专项核对开始 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    out(f"Python {sys.version.split()[0]} | NumPy {np.__version__} | root={ROOT}")
    out(f"固定解包块 STREAM_CHUNK_BYTES={CHUNK}（不随秩增长）")

    func_root = build_root(ROOT / "weights" / "base_head.npz", with_big=False)
    mem_root = build_root(ROOT / "weights" / "base_head.npz", with_big=True)
    switch_root = build_root(ROOT / "weights" / "base_head.npz", with_big=False)
    http_root = build_root(ROOT / "weights" / "base_head.npz", with_big=False)
    out(f"临时根：func={func_root}")
    out(f"临时根：mem ={mem_root}")
    out(f"临时根：switch={switch_root}")
    out(f"临时根：http={http_root}")

    for fn, arg in ((section_reader_invariants, mem_root),
                    (section_failure_and_move_away, func_root),
                    (section_normal_switch_inprocess, switch_root)):
        try:
            fn(arg)
        except Exception:  # noqa: BLE001
            import traceback
            out(f"  [ERROR] {fn.__name__} 段异常：")
            out(traceback.format_exc())
            global FAIL
            FAIL += 1

    try:
        section_memory_probe(mem_root)
    except Exception:  # noqa: BLE001
        import traceback
        out("  [ERROR] section_memory_probe 段异常：")
        out(traceback.format_exc())
        FAIL += 1

    try:
        section_http(http_root)
    except Exception:  # noqa: BLE001
        import traceback
        out("  [ERROR] section_http 段异常：")
        out(traceback.format_exc())
        FAIL += 1

    for root in (func_root, mem_root, switch_root, http_root):
        shutil.rmtree(root, ignore_errors=True)

    section("核对汇总")
    out(f"SWAP VERIFY PASS={PASS}  FAIL={FAIL}")
    out(f"报告已写入 {REPORT_PATH}")
    REPORT_PATH.write_text("\n".join(BUF) + "\n", encoding="utf-8")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
