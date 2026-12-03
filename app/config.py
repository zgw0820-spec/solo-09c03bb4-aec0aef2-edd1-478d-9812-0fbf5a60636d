"""应用路径与运行参数配置。

所有路径都可用环境变量覆盖，便于 Docker Compose 挂载和本地测试。
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _path(env_name: str, default: Path) -> Path:
    value = os.environ.get(env_name)
    return Path(value).expanduser() if value else default


WEIGHTS_DIR: Path = _path("WEIGHTS_DIR", PROJECT_ROOT / "weights")
CONFIG_DIR: Path = _path("CONFIG_DIR", PROJECT_ROOT / "config")
REGISTRY_PATH: Path = _path("REGISTRY_PATH", CONFIG_DIR / "adapters.json")
MODEL_CONFIG_PATH: Path = _path("MODEL_CONFIG_PATH", CONFIG_DIR / "model_config.json")
EXAMPLE_FILE: Path = _path("EXAMPLE_FILE", PROJECT_ROOT / "examples" / "mixed_batch.txt")
STATIC_DIR: Path = Path(__file__).resolve().parent / "static"

HOST: str = os.environ.get("HOST", "0.0.0.0")
PORT: int = int(os.environ.get("PORT", "8000"))

# 单次提交允许的最大行数（防止粘贴超大文本拖垮线程池）
MAX_ROWS: int = int(os.environ.get("MAX_ROWS", "2000"))
MAX_TEXT_BYTES: int = int(os.environ.get("MAX_TEXT_BYTES", str(8 * 1024 * 1024)))
