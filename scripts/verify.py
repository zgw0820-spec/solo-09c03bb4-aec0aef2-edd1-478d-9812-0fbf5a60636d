#!/usr/bin/env python3
"""交付前核对脚本：混合批 / 坏权重 / 单跑一致性 / 并发与单槽驻留 / HTTP 端到端。

运行：
  python3 scripts/verify.py                 # 默认在 127.0.0.1:8765 拉起 uvicorn 子进程
  VERIFY_PORT=8766 python3 scripts/verify.py

只依赖 NumPy + 标准库（HTTP 用 urllib）。结果同时打印并写入 reports/verify-output.txt。
退出码：全部通过为 0，否则为 1。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.engine import InferenceService  # noqa: E402
from app.parsing import parse_paste_text  # noqa: E402

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)
REPORT_PATH = REPORT_DIR / "verify-output.txt"
SERVER_LOG = REPORT_DIR / "uvicorn-verify.log"

BUF: list[str] = []
PASS = 0
FAIL = 0
MAX_LOGIT_DIFF = 0.0
MAX_PROB_DIFF = 0.0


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


# ---------------------------------------------------------------- 参考实现
MODEL_CFG = json.loads((ROOT / "config" / "model_config.json").read_text(encoding="utf-8"))
REGISTRY = json.loads((ROOT / "config" / "adapters.json").read_text(encoding="utf-8"))["lines"]
BASE_NPZ = np.load(ROOT / "weights" / MODEL_CFG["base_weight_file"])
W0, B0 = BASE_NPZ["W"].astype(np.float64), BASE_NPZ["b"].astype(np.float64)
D = int(MODEL_CFG["feature_dim"])
CLASSES = MODEL_CFG["classes"]


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def gold_single(line: str, x: np.ndarray, registry: dict | None = None,
                weights_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """直接从磁盘权重计算“各自单跑”的 gold logits/probs（绕过服务缓存）。"""
    reg = registry if registry is not None else REGISTRY
    wdir = weights_dir if weights_dir is not None else ROOT / "weights"
    spec = reg[line]
    path = Path(spec["file"])
    if not path.is_absolute():
        path = wdir / path
    d = np.load(path, allow_pickle=False)
    A = np.asarray(d["A"], dtype=np.float64)
    B = np.asarray(d["B"], dtype=np.float64)
    alpha = float(np.asarray(d["alpha"]).item()) if "alpha" in d else 1.0
    r = A.shape[0]
    z0 = x @ W0.T + B0
    z = z0 + (alpha / r) * ((x @ A.T) @ B.T)
    return z, softmax_np(z)


def row_vs_gold(row: dict, line: str, x: np.ndarray, **kw) -> tuple[float, float]:
    z_gold, p_gold = gold_single(line, x, **kw)
    z_hat = np.asarray(row["logits"], dtype=np.float64)
    p_hat = np.asarray(row["probs"], dtype=np.float64)
    return float(np.max(np.abs(z_hat - z_gold))), float(np.max(np.abs(p_hat - p_gold)))


# ---------------------------------------------------------------- HTTP 工具
def http_request(method: str, url: str, payload: dict | None = None, timeout: int = 60):
    """返回 (status, body)。JSON 响应解析为 dict；其他响应返回原始文本。"""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )

    def _decode(raw: bytes):
        text = raw.decode("utf-8", errors="replace")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, _decode(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, _decode(exc.read())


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


# ---------------------------------------------------------------- 各测试段
def test_equivalence_inprocess() -> None:
    section("1. 批量结果 vs 各自单跑（进程内，两套不同秩 LoRA）")
    svc = InferenceService()
    svc_single = InferenceService()  # 独立实例，走 predict_single 单行代码路径
    rng = np.random.default_rng(20261203)

    plan = [("SMT-A1", 4), ("ASSY-B2", 5), ("SMT-A1", 2), ("ASSY-B2", 3)]
    lines = []
    seq = 0
    for line, n in plan:
        for _ in range(n):
            seq += 1
            x = rng.normal(0.0, 1.0, size=D)
            # .17g 保证 float64 往返一致，gold 与服务解析到的是同一个数
            lines.append(f"{line}," + ",".join(f"{v:.17g}" for v in x))
    text = "\n".join(lines)
    parsed_all = parse_paste_text(text, D)
    used_x = {p.seq: np.asarray(p.features, dtype=np.float64) for p in parsed_all}

    t0 = time.perf_counter()
    res = svc.process_text(text)
    out(f"  批处理耗时 {res['elapsed_ms']} ms，batch={res['batch_id']}")

    check("本批底模前向恰好 1 次", res["base_forward_count"] == 1,
          f"base_forward_count={res['base_forward_count']}")
    check("返回行数与输入一致", res["total_rows"] == seq and len(res["rows"]) == seq)
    check("行序严格按原序（seq=1..N）",
          [r["seq"] for r in res["rows"]] == list(range(1, seq + 1)))
    check("全部行成功（仅两条可用产线）", res["ok_rows"] == seq and res["failed_rows"] == 0,
          f"ok={res['ok_rows']} failed={res['failed_rows']}")
    check("本批适配器加载 2 次（SMT r2 + ASSY r8 各一次）",
          res["adapter_load_count"] == 2, f"load_count={res['adapter_load_count']}")

    global MAX_LOGIT_DIFF, MAX_PROB_DIFF
    worst_z = worst_p = 0.0
    worst_single = 0.0
    for r in res["rows"]:
        line = r["line"]
        x = used_x[r["seq"]]
        dz, dp = row_vs_gold(r, line, x)
        worst_z = max(worst_z, dz)
        worst_p = max(worst_p, dp)
        single = svc_single.predict_single(line, x.tolist())
        ds = float(np.max(np.abs(np.asarray(single["probs"]) - np.asarray(r["probs"]))))
        worst_single = max(worst_single, ds)
        check(f"行#{r['seq']} {line} 与磁盘 gold 一致 (logits Δ={dz:.2e})",
              dz < 1e-9 and dp < 1e-12,
              f"pred={r['predicted_zh']} score={r['score']:.6f} pΔ={dp:.2e}")
    MAX_LOGIT_DIFF, MAX_PROB_DIFF = worst_z, worst_p
    check("批量 vs predict_single 单行路径概率一致", worst_single < 1e-12,
          f"max prob Δ={worst_single:.2e}")
    out(f"  最大 logits 绝对差 = {worst_z:.3e}；最大概率绝对差 = {worst_p:.3e}；"
        f"批量/单跑概率差 = {worst_single:.3e}")


def test_shipped_bad_and_example() -> None:
    section("2. 随仓混合示例：坏权重 / 未注册 / 维度错误的行级隔离")
    svc = InferenceService()
    example_text = (ROOT / "examples" / "mixed_batch.txt").read_text(encoding="utf-8")
    res = svc.process_text(example_text)
    (REPORT_DIR / "mixed_batch_inprocess.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    expect = {
        1: ("SMT-A1", True, None),
        2: ("SMT-A1", True, None),
        3: ("ASSY-B2", True, None),
        4: ("PACK-C3", False, "ADAPTER_SHAPE"),
        5: ("SMT-A1", True, None),
        6: ("ASSY-B2", True, None),
        7: ("UNKNOWN-D9", False, "ADAPTER_NOT_CONFIGURED"),
        8: ("SMT-A1", False, "PARSE_DIM_MISMATCH"),
    }
    check("示例解析出 8 个数据行", res["total_rows"] == 8, f"total={res['total_rows']}")
    check("本批底模前向 1 次（7 个有效向量堆叠）", res["base_forward_count"] == 1)
    check("成功 5 行 / 失败 3 行", res["ok_rows"] == 5 and res["failed_rows"] == 3,
          f"ok={res['ok_rows']} failed={res['failed_rows']}")
    check("本批成功加载适配器 2 次", res["adapter_load_count"] == 2,
          f"loads={res['adapter_load_count']}")
    check("适配器失败事件 2 个（坏形状 + 未注册）", res["adapter_load_failures"] == 2,
          f"failures={res['adapter_load_failures']}")

    parsed = {p.seq: p for p in parse_paste_text(example_text, D)}
    for seq, (line, ok, code) in expect.items():
        r = res["rows"][seq - 1]
        cond_line = r["line"] == line
        cond_ok = r["ok"] is ok
        cond_code = (r["error_code"] == code) if code else r["error_code"] is None
        check(f"行#{seq} {line} -> {'成功' if ok else '失败/' + str(code)}",
              cond_line and cond_ok and cond_code,
              f"actual ok={r['ok']} code={r['error_code']} err={r['error']}")
        if ok:
            x = np.asarray(parsed[seq].features)
            dz, dp = row_vs_gold(r, line, x)
            check(f"行#{seq} 分数与单跑一致", dz < 1e-9, f"logits Δ={dz:.2e} pΔ={dp:.2e} "
                  f"pred={r['predicted_zh']} score={r['score']:.4f}")
    out("  坏权重行错误信息：" + str(res["rows"][3]["error"]))
    out("  未注册行错误信息：" + str(res["rows"][6]["error"]))
    out("  维度错误行错误信息：" + str(res["rows"][7]["error"]))


def test_temp_bad_weight_modes() -> None:
    section("3. 临时注册表：文件缺失 / 文件损坏 / 形状错误 三种坏权重 + 好权重隔离")
    with tempfile.TemporaryDirectory(prefix="lora-verify-") as tmp:
        tdir = Path(tmp)
        # 共享底模不属于适配器注册表，临时目录里放一份相同的 base_head.npz
        import shutil
        shutil.copy2(ROOT / "weights" / "base_head.npz", tdir / "base_head.npz")
        rng = np.random.default_rng(99)
        # 一套可用的秩 3 适配器
        A_good = rng.normal(size=(3, D)); B_good = rng.normal(size=(4, 3))
        np.savez(tdir / "good_r3.npz", A=A_good, B=B_good,
                 alpha=np.float64(3.0), rank=np.int64(3), line=np.array("GOOD-LINE"))
        # 一套形状错误（秩不一致）
        np.savez(tdir / "shapebad.npz", A=rng.normal(size=(2, D)),
                 B=rng.normal(size=(4, 3)), alpha=np.float64(2.0))
        # 一个损坏文件（非 zip/npz）
        (tdir / "corrupt.npz").write_bytes(b"NOT-A-NPZ-FILE\x00\x01\x02 corrupted payload")
        registry = {"version": 1, "lines": {
            "GOOD-LINE": {"file": "good_r3.npz", "label": "临时好线 r3"},
            "MISS-LINE": {"file": "does_not_exist.npz"},
            "CORRUPT-LINE": {"file": "corrupt.npz"},
            "SHAPE-LINE": {"file": "shapebad.npz"},
        }}
        reg_path = tdir / "adapters.json"
        reg_path.write_text(json.dumps(registry, ensure_ascii=False), encoding="utf-8")

        svc = InferenceService(registry_path=reg_path, weights_dir=tdir,
                               model_config_path=ROOT / "config" / "model_config.json")
        xs = {ln: rng.normal(size=D) for ln in registry["lines"]}
        text = "\n".join(f"{ln}," + ",".join(f"{v:.17g}" for v in xs[ln])
                         for ln in ["GOOD-LINE", "MISS-LINE", "CORRUPT-LINE",
                                    "SHAPE-LINE", "GOOD-LINE"])
        res = svc.process_text(text)
        by_line_seq = {r["seq"]: r for r in res["rows"]}
        check("5 行全部得到终态（无异常抛出）", len(res["rows"]) == 5)
        check("GOOD-LINE 两行成功", all(by_line_seq[i]["ok"] for i in (1, 5)))
        check("MISS-LINE -> ADAPTER_NOT_FOUND",
              by_line_seq[2]["error_code"] == "ADAPTER_NOT_FOUND",
              by_line_seq[2]["error"])
        check("CORRUPT-LINE -> ADAPTER_UNREADABLE",
              by_line_seq[3]["error_code"] == "ADAPTER_UNREADABLE",
              by_line_seq[3]["error"])
        check("SHAPE-LINE -> ADAPTER_SHAPE",
              by_line_seq[4]["error_code"] == "ADAPTER_SHAPE",
              by_line_seq[4]["error"])
        # 好行分数与临时权重 gold 一致
        for seq in (1, 5):
            r = by_line_seq[seq]
            z_gold, p_gold = gold_single("GOOD-LINE", xs["GOOD-LINE"],
                                         registry=registry["lines"], weights_dir=tdir)
            dz = float(np.max(np.abs(np.asarray(r["logits"]) - z_gold)))
            check(f"临时好权重行#{seq} 分数与单跑一致", dz < 1e-9, f"Δ={dz:.2e}")
        snap = svc.manager.snapshot()
        check("管理器始终单槽（lora_resident_slots=1）", snap["lora_resident_slots"] == 1,
              str(snap))
        check("失败加载后驻留仍为最后成功的 GOOD-LINE（坏权重未污染驻留）",
              snap["resident_line"] == "GOOD-LINE", f"resident={snap['resident_line']}")


def test_single_slot_eviction_and_concurrency() -> None:
    section("4. 单槽淘汰 + 8 线程并发批处理（加载器 spy 观测串行度）")
    svc = InferenceService()
    X = np.random.default_rng(5).normal(size=(6, D))

    d1, e1 = svc.manager.apply("SMT-A1", X)
    check("首次 apply SMT-A1 状态 loaded", e1["state"] == "loaded" and e1["rank"] == 2)
    check("驻留行=SMT-A1", svc.manager.resident_line == "SMT-A1")
    d2, e2 = svc.manager.apply("ASSY-B2", X)
    check("切换 ASSY-B2 触发 loaded（旧槽被淘汰）", e2["state"] == "loaded" and e2["rank"] == 8)
    check("驻留行=ASSY-B2 且槽位=1",
          svc.manager.resident_line == "ASSY-B2" and svc.manager.snapshot()["lora_resident_slots"] == 1)
    d3, e3 = svc.manager.apply("ASSY-B2", X)
    check("同一适配器再次 apply 命中驻留、不读盘", e3["state"] == "resident_hit")
    check("两次不同秩增量形状正确", d1.shape == (6, 4) and d2.shape == (6, 4))

    # ---- 并发压测：spy 包裹底层加载，放大加载窗口并统计同时加载数 ----
    mgr = svc.manager
    orig_load = mgr._load_adapter_locked
    gauge = {"active": 0, "max_active": 0}
    gauge_lock = threading.Lock()
    sampler_stop = threading.Event()
    observed_slots = set()
    observed_lines = set()

    def spy_load(line, spec):
        with gauge_lock:
            gauge["active"] += 1
            gauge["max_active"] = max(gauge["max_active"], gauge["active"])
        time.sleep(0.03)  # 放大磁盘/加载窗口，让并发交错更易观测
        try:
            return orig_load(line, spec)
        finally:
            with gauge_lock:
                gauge["active"] -= 1

    def sampler():
        while not sampler_stop.is_set():
            snap = mgr.snapshot()
            observed_slots.add(snap["lora_resident_slots"])
            observed_lines.add(snap["resident_line"])
            time.sleep(0.002)

    mgr._load_adapter_locked = spy_load  # type: ignore[method-assign]
    st = threading.Thread(target=sampler, daemon=True)
    st.start()

    n_threads = 8
    results_box: list[dict] = [None] * n_threads  # type: ignore[list-item]
    errors_box: list[str] = []

    def worker(tid: int) -> None:
        try:
            rng = np.random.default_rng(1000 + tid)
            rows_text = []
            for line, n in (("SMT-A1", 3), ("ASSY-B2", 3)):
                for _ in range(n):
                    x = rng.normal(size=D)
                    rows_text.append((line, x))
            text = "\n".join(f"{ln}," + ",".join(f"{v:.17g}" for v in x)
                             for ln, x in rows_text)
            results_box[tid] = svc.process_text(text)
        except Exception as exc:  # noqa: BLE001
            errors_box.append(f"thread {tid}: {exc!r}")

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    t_start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    wall = time.perf_counter() - t_start
    sampler_stop.set()
    st.join(timeout=5)
    mgr._load_adapter_locked = orig_load  # type: ignore[method-assign]

    check("8 个并发批次全部无异常", not errors_box, "; ".join(errors_box))
    check("采样期间管理器槽位恒为 1", observed_slots == {1}, f"observed_slots={observed_slots}")
    check("加载临界区串行（spy 观测最大并发加载数=1）", gauge["max_active"] == 1,
          f"max_active={gauge['max_active']}")
    all_ok = True
    base_counts = set()
    load_counts = []
    for i, res in enumerate(results_box):
        if res is None:
            all_ok = False
            continue
        base_counts.add(res["base_forward_count"])
        load_counts.append(res["adapter_load_count"])
        if res["failed_rows"] != 0:
            all_ok = False
            out(f"    批次 {i} 存在失败行: "
                + "; ".join(f"#{r['seq']}:{r['error_code']}" for r in res["rows"] if not r["ok"]))
    check("8 个并发批次所有行均成功且每批底模前向=1", all_ok and base_counts == {1},
          f"base_counts={base_counts}")
    out(f"  8 并发批次墙钟 {wall:.2f}s；各批适配器加载次数 {load_counts}；"
        f"采样到驻留产线 {sorted(l for l in observed_lines if l)}")
    out("  说明：单槽 + 锁导致跨批换线时会重新加载（加载次数随交错上升），"
        "这正是“内存最多一套 LoRA”的预期代价。")


def test_http_end_to_end(base: str, port: int) -> None:
    section(f"5. HTTP 端到端（真实 uvicorn 子进程 127.0.0.1:{port}）")
    status, html = http_request("GET", base + "/")
    check("GET / 返回 200 页面", status == 200 and "缺陷分类 LoRA 推理平台" in html,
          f"status={status} len={len(html)}")

    status, health = http_request("GET", base + "/api/health")
    check("GET /api/health ok", status == 200 and health.get("status") == "ok", str(health))

    status, state = http_request("GET", base + "/api/state")
    check("GET /api/state 200 且含计数/驻留/注册表",
          status == 200 and "counters" in state and "resident" in state
          and len(state.get("registry", [])) == 3,
          f"status={status} registry={len(state.get('registry', []))}")
    bad_reg = next(r for r in state["registry"] if r["line"] == "PACK-C3")
    check("注册表中坏权重文件确实存在（内容是坏形状，而非缺文件）",
          bad_reg["file_exists"] is True and bad_reg["size_bytes"] > 0,
          f"{bad_reg['file']} {bad_reg['size_bytes']}B")

    status, example_resp = http_request("GET", base + "/api/example")
    check("GET /api/example 返回混合示例文本",
          status == 200 and "SMT-A1" in example_resp.get("text", "") and "PACK-C3" in example_resp["text"])

    # ---- 混合批 over HTTP（随仓示例） ----
    example_text = (ROOT / "examples" / "mixed_batch.txt").read_text(encoding="utf-8")
    status, res = http_request("POST", base + "/api/predict/text", {"text": example_text})
    (REPORT_DIR / "mixed_batch_response.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    check("POST /api/predict/text 200", status == 200, f"status={status}")
    check("HTTP 混合批：5 成功 / 3 失败，底模前向 1，加载 2",
          res.get("ok_rows") == 5 and res.get("failed_rows") == 3
          and res.get("base_forward_count") == 1 and res.get("adapter_load_count") == 2,
          f"ok={res.get('ok_rows')} failed={res.get('failed_rows')} "
          f"base={res.get('base_forward_count')} loads={res.get('adapter_load_count')}")
    codes = {r["seq"]: r["error_code"] for r in res["rows"] if not r["ok"]}
    check("HTTP 坏权重/未注册/维度错误分别落在第 4/7/8 行",
          codes == {4: "ADAPTER_SHAPE", 7: "ADAPTER_NOT_CONFIGURED", 8: "PARSE_DIM_MISMATCH"},
          str(codes))

    # ---- 随机混合批：HTTP 分数 vs gold ----
    rng = np.random.default_rng(314159)
    batch_rows = []
    vectors = {}
    seq = 0
    for line, n in (("SMT-A1", 6), ("ASSY-B2", 6)):
        for _ in range(n):
            seq += 1
            x = rng.normal(size=D)
            vectors[seq] = (line, x)
            batch_rows.append(f"{line}," + ",".join(f"{v:.17g}" for v in x))
    status, res2 = http_request("POST", base + "/api/predict/text",
                                {"text": "\n".join(batch_rows)})
    check("HTTP 随机混合批 200 且 12 行全成功",
          status == 200 and res2.get("failed_rows") == 0 and res2.get("total_rows") == 12,
          f"status={status} failed={res2.get('failed_rows')}")
    worst = 0.0
    for r in res2["rows"]:
        line, x = vectors[r["seq"]]
        dz, dp = row_vs_gold(r, line, x)
        worst = max(worst, dz)
    check("HTTP 批量分数与磁盘单跑 gold 一致（logits max Δ<1e-9）", worst < 1e-9,
          f"max Δ={worst:.2e}")

    # ---- JSON API 行级失败 ----
    status, resj = http_request("POST", base + "/api/predict", {"rows": [
        {"line": "SMT-A1", "features": [0.1] * D},
        {"line": "PACK-C3", "features": [0.2] * D},
        {"line": "SMT-A1", "features": [1.0] * 3},
    ]})
    check("POST /api/predict(JSON) 200 且逐行隔离",
          status == 200 and [r["ok"] for r in resj["rows"]] == [True, False, False]
          and resj["rows"][1]["error_code"] == "ADAPTER_SHAPE"
          and resj["rows"][2]["error_code"] == "PARSE_DIM_MISMATCH",
          f"status={status} codes={[r.get('error_code') for r in resj.get('rows', [])]}")

    # ---- 两批（实际 4 批）同时提交：计数核对 ----
    _, before = http_request("GET", base + "/api/state")
    base_before = before["counters"]["base_forwards_total"]
    batches_before = before["counters"]["batches_total"]
    conc_batches = []
    crng = np.random.default_rng(271828)
    for b in range(4):
        rows = []
        for line in ("SMT-A1", "ASSY-B2"):
            for _ in range(3):
                x = crng.normal(size=D)
                rows.append((line, x))
        conc_batches.append(rows)

    def post_conc(bidx: int):
        text = "\n".join(f"{ln}," + ",".join(f"{v:.17g}" for v in x)
                         for ln, x in conc_batches[bidx])
        st, body = http_request("POST", base + "/api/predict/text", {"text": text}, timeout=120)
        return bidx, st, body

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        conc_results = list(pool.map(post_conc, range(4)))
    wall = time.perf_counter() - t0

    all_ok = all(st == 200 and b.get("failed_rows") == 0
                 and b.get("base_forward_count") == 1 for _, st, b in conc_results)
    check("4 个并发 HTTP 批次全部 200、全部行成功、每批 base_forward=1", all_ok,
          f"statuses={[st for _, st, _ in conc_results]} wall={wall:.2f}s")

    # 并发批次分数也与 gold 对齐（按各自向量）
    worst_c = 0.0
    for bidx, _, b in conc_results:
        for r in b["rows"]:
            line, x = conc_batches[bidx][r["seq"] - 1]
            dz, _ = row_vs_gold(r, line, x)
            worst_c = max(worst_c, dz)
    check("并发批次返回分数仍与各自单跑一致", worst_c < 1e-9, f"max Δ={worst_c:.2e}")

    _, after = http_request("GET", base + "/api/state")
    base_after = after["counters"]["base_forwards_total"]
    batches_after = after["counters"]["batches_total"]
    check("服务累计底模前向在并发后恰好 +4（两批同时提交也各只前向一次）",
          base_after - base_before == 4,
          f"before={base_before} after={base_after} delta={base_after - base_before}")
    check("服务累计批次数 +4", batches_after - batches_before == 4,
          f"delta={batches_after - batches_before}")
    check("并发结束后单槽驻留状态可读取且槽位=1",
          after["resident"].get("lora_resident_slots") == 1
          and after["resident"].get("resident_line") in ("SMT-A1", "ASSY-B2"),
          str(after["resident"]))
    out("  各并发批本批适配器加载次数："
        + str([b.get("adapter_load_count") for _, _, b in conc_results]))
    out(f"  并发窗口墙钟 {wall:.2f}s；服务累计计数：{json.dumps(after['counters'], ensure_ascii=False)}")
    return after


def main() -> int:
    global PASS, FAIL
    out(f"验证开始 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    out(f"Python {sys.version.split()[0]} | NumPy {np.__version__} | root={ROOT}")

    # 先做不依赖服务器的测试；每段独立容错，单段异常不影响后续段
    for fn in (test_equivalence_inprocess,
               test_shipped_bad_and_example,
               test_temp_bad_weight_modes,
               test_single_slot_eviction_and_concurrency):
        try:
            fn()
        except Exception:  # noqa: BLE001
            import traceback
            out(f"  [ERROR] {fn.__name__} 段异常：")
            out(traceback.format_exc())
            FAIL += 1

    # 拉起真实 uvicorn 子进程
    port = int(os.environ.get("VERIFY_PORT", "8765"))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    log_f = open(SERVER_LOG, "wb")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "info"],
        cwd=str(ROOT), env=env, stdout=log_f, stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        if wait_health(base):
            out(f"\nuvicorn 子进程已就绪 (pid={proc.pid}, port={port})")
            try:
                test_http_end_to_end(base, port)
            except Exception as exc:  # noqa: BLE001
                import traceback
                out("  [ERROR] HTTP 测试段异常：")
                out(traceback.format_exc())
                FAIL += 1
        else:
            check("uvicorn 子进程健康检查通过", False, f"见 {SERVER_LOG}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        log_f.close()

    section("核对汇总")
    out(f"PASS={PASS}  FAIL={FAIL}")
    out(f"批量/单跑最大 logits 偏差(随机批) = {MAX_LOGIT_DIFF:.3e}；最大概率偏差 = {MAX_PROB_DIFF:.3e}")
    out(f"报告已写入 {REPORT_PATH}")
    REPORT_PATH.write_text("\n".join(BUF) + "\n", encoding="utf-8")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
