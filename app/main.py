"""FastAPI 入口：页面 + 文本/JSON 批量推理 + 运行状态。

启动：
  本地：python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
  容器：docker compose up --build
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import __version__, config
from .engine import InferenceService

logger = logging.getLogger("defect-lora")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

service: InferenceService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    logger.info("加载模型配置 %s", config.MODEL_CONFIG_PATH)
    service = InferenceService(
        model_config_path=config.MODEL_CONFIG_PATH,
        registry_path=config.REGISTRY_PATH,
        weights_dir=config.WEIGHTS_DIR,
    )
    logger.info("共享底模就绪: %s W=%s", service.base.file, service.base.W.shape)
    for item in service.manager.registry_view():
        logger.info("注册表产线 %-12s -> %s exists=%s%s",
                    item["line"], item["file"], item["file_exists"],
                    f" ({item['size_bytes']} bytes)" if item["file_exists"] else "  <-- 缺失")
    logger.info("服务启动完成，页面: http://%s:%s/", config.HOST, config.PORT)
    yield


app = FastAPI(
    title="多产线缺陷分类 LoRA 推理平台",
    version=__version__,
    description="共享 NumPy 线性分类底模 + 每产线独立 LoRA；每批一次底模前向，LoRA 单槽驻留。",
    lifespan=lifespan,
)


class TextRequest(BaseModel):
    text: str = Field(..., description="多行粘贴文本：每行 产线名 + 16 维特征向量")


class RowInput(BaseModel):
    line: str = Field(default="", description="产线名，需在 adapters.json 注册")
    features: list[Any] = Field(default_factory=list, description="特征向量（长度 16 的数字数组）")


class RowsRequest(BaseModel):
    rows: list[RowInput] = Field(default_factory=list)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(config.STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> JSONResponse:
    return JSONResponse(status_code=204, content=None)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "service_loaded": service is not None,
        "feature_dim": service.dim if service else None,
    }


@app.get("/api/state")
def state() -> dict[str, Any]:
    assert service is not None, "service not initialized"
    return service.state()


@app.get("/api/swap-status")
def swap_status() -> dict[str, Any]:
    """换入过程的无锁实时遥测（页面在提交期间高频轮询用）。

    换入临界区由管理器锁串行保护；本端点只读原子引用与计数字段，
    即使换入正在进行也立即返回当前阶段（probe/materialize/commit）。
    """
    assert service is not None, "service not initialized"
    return service.manager.swap_status()


@app.get("/api/example")
def example() -> dict[str, str]:
    try:
        text = config.EXAMPLE_FILE.read_text(encoding="utf-8")
    except OSError as exc:
        return JSONResponse(status_code=404, content={"detail": f"示例文件不可读: {exc}"})
    return {"text": text, "path": str(config.EXAMPLE_FILE)}


@app.post("/api/predict/text")
def predict_text(req: TextRequest) -> dict[str, Any]:
    assert service is not None, "service not initialized"
    if not req.text or not req.text.strip():
        return JSONResponse(status_code=400, content={"detail": "粘贴内容为空：请输入至少一行“产线名 + 特征向量”"})
    if len(req.text.encode("utf-8")) > config.MAX_TEXT_BYTES:
        return JSONResponse(status_code=413,
                             content={"detail": f"文本过大，上限 {config.MAX_TEXT_BYTES} 字节"})
    # 行数上限在解析后由引擎自然处理；这里先做粗粒度保护
    line_count = sum(1 for ln in req.text.splitlines() if ln.strip() and not ln.strip().startswith("#"))
    if line_count > config.MAX_ROWS:
        return JSONResponse(status_code=413,
                             content={"detail": f"行数 {line_count} 超过单批上限 {config.MAX_ROWS}"})
    result = service.process_text(req.text)
    logger.info("batch=%s mode=text rows=%d ok=%d failed=%d base_forward=1 adapter_loaded=%d",
                result["batch_id"], result["total_rows"], result["ok_rows"],
                result["failed_rows"], result["adapter_load_count"])
    return result


@app.post("/api/predict")
def predict_rows(req: RowsRequest) -> dict[str, Any]:
    assert service is not None, "service not initialized"
    if not req.rows:
        return JSONResponse(status_code=400, content={"detail": "rows 为空：请提交至少一行"})
    if len(req.rows) > config.MAX_ROWS:
        return JSONResponse(status_code=413,
                             content={"detail": f"行数 {len(req.rows)} 超过单批上限 {config.MAX_ROWS}"})
    result = service.process_rows([r.model_dump() for r in req.rows])
    logger.info("batch=%s mode=json rows=%d ok=%d failed=%d base_forward=1 adapter_loaded=%d",
                result["batch_id"], result["total_rows"], result["ok_rows"],
                result["failed_rows"], result["adapter_load_count"])
    return result
