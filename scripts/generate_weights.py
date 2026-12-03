#!/usr/bin/env python3
"""生成缺陷分类平台所需的全部 NumPy 权重与示例粘贴文本。

产物（默认写入项目根目录）：
  weights/base_head.npz              共享固定线性分类头 W0 (C,D), b0 (C,)
  weights/lora_smt_a1_r2.npz         SMT-A1 线 LoRA，秩 r=2（可用）
  weights/lora_assy_b2_r8.npz        ASSY-B2 线 LoRA，秩 r=8（可用，不同秩）
  weights/lora_pack_c3_bad.npz       PACK-C3 线坏权重：A/B 秩不一致（形状错误）
  config/model_config.json            维度/类别等模型配置
  examples/mixed_batch.txt            页面“填入示例”/试跑用的混合批文本

仅依赖 NumPy。用法：
  python3 scripts/generate_weights.py [--out-root DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SEED = 20261203
D = 16
C = 4
CLASSES = ["normal", "scratch", "dent", "stain"]
LABELS_ZH = ["正常", "划痕", "凹陷", "污渍"]


def write_npz(path: Path, **arrays: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # np.savez 会给不以 .npz 结尾的路径自动追加 .npz，临时名必须以 .npz 结尾
    tmp = path.parent / (path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    print(f"  wrote {path} ({path.stat().st_size} bytes)")


def fmt_vec(x: np.ndarray) -> str:
    return ",".join(f"{float(v):.6f}" for v in x)


def main() -> int:
    ap = argparse.ArgumentParser(description="生成底模/LoRA 权重与示例批文本")
    ap.add_argument("--out-root", default=str(Path(__file__).resolve().parents[1]),
                    help="项目根目录（默认脚本上级目录）")
    args = ap.parse_args()
    root = Path(args.out_root).resolve()
    wdir = root / "weights"
    edir = root / "examples"
    cdir = root / "config"
    wdir.mkdir(parents=True, exist_ok=True)
    edir.mkdir(parents=True, exist_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    # ---- 共享底模：固定线性分类头 ----
    W0 = rng.normal(0.0, 0.9, size=(C, D)).astype(np.float64)
    b0 = rng.normal(0.0, 0.15, size=C).astype(np.float64)
    write_npz(wdir / "base_head.npz", W=W0, b=b0)

    config = {
        "feature_dim": D,
        "num_classes": C,
        "classes": CLASSES,
        "class_labels_zh": LABELS_ZH,
        "base_weight_file": "base_head.npz",
        "description": "多产线共享的缺陷分类底模：固定 NumPy 线性分类头 z = X @ W0.T + b0。",
        "seed": SEED,
    }
    (cdir / "model_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"  wrote {cdir / 'model_config.json'} (D={D}, C={C})")

    # ---- 两套可用 LoRA：不同秩 ----
    def make_good(fname: str, line: str, rank: int, alpha: float, seed_off: int) -> None:
        r = np.random.default_rng(SEED + seed_off)
        A = r.normal(0.0, 0.25, size=(rank, D)).astype(np.float64)   # (r, D)
        B = r.normal(0.0, 0.25, size=(C, rank)).astype(np.float64)  # (C, r)
        write_npz(
            wdir / fname,
            A=A,
            B=B,
            alpha=np.float64(alpha),
            rank=np.int64(rank),
            line=np.array(line),
        )
        print(f"    {line}: rank={rank} alpha={alpha} scale={alpha / rank:.4f} "
              f"A{A.shape} B{B.shape}")

    make_good("lora_smt_a1_r2.npz", "SMT-A1", rank=2, alpha=2.0, seed_off=1)
    make_good("lora_assy_b2_r8.npz", "ASSY-B2", rank=8, alpha=8.0, seed_off=2)

    # ---- 一套坏权重：A 的秩=2，B 的内维=3，形状互相矛盾（服务校验必须拒绝）----
    rbad = np.random.default_rng(SEED + 3)
    A_bad = rbad.normal(0.0, 0.25, size=(2, D)).astype(np.float64)
    B_bad = rbad.normal(0.0, 0.25, size=(C, 3)).astype(np.float64)  # 与 A.shape[0]=2 不一致
    write_npz(
        wdir / "lora_pack_c3_bad.npz",
        A=A_bad,
        B=B_bad,
        alpha=np.float64(2.0),
        rank=np.int64(2),
        line=np.array("PACK-C3"),
    )
    print(f"    PACK-C3 BAD: A{A_bad.shape} B{B_bad.shape} (rank mismatch 2 vs 3)")

    # ---- 混合批示例文本 ----
    # 用 W0 的类别方向构造“原型 + 噪声”特征，让示例预测类别稳定可解释。
    def prototype(target_cls: int, noise: float, prng: np.random.Generator) -> np.ndarray:
        direction = W0[target_cls] / (np.linalg.norm(W0[target_cls]) + 1e-12)
        return 1.6 * direction + prng.normal(0.0, noise, size=D)

    ex = np.random.default_rng(SEED + 99)
    lines: list[str] = [
        "# 混合批示例：每行 = 产线名 + 16 维特征向量（逗号/空格/制表符分隔均可）",
        "# 包含：两条正常 LoRA 产线（秩 2 / 秩 8）、一条坏权重产线、一条未注册产线、一条维度错误行",
    ]
    plan = [
        ("SMT-A1", 0, 0.10),
        ("SMT-A1", 1, 0.12),
        ("ASSY-B2", 2, 0.10),
        ("PACK-C3", 3, 0.12),          # 坏权重 -> 该行失败
        ("SMT-A1", 3, 0.10),
        ("ASSY-B2", 0, 0.14),
        ("UNKNOWN-D9", 1, 0.10),       # 未注册 -> 该行失败
    ]
    for line, cls, noise in plan:
        x = prototype(cls, noise, ex)
        lines.append(f"{line},{fmt_vec(x)}")
    # 维度错误的行（只有 3 个数）-> 解析阶段失败，不依赖任何权重
    lines.append("SMT-A1,0.120000,-0.340000,0.560000")
    (edir / "mixed_batch.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  wrote {edir / 'mixed_batch.txt'} ({len(plan) + 1} data rows)")

    print("\nDone. 启动服务： docker compose up --build  或  "
          "python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
