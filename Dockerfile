# 多产线缺陷分类 LoRA 推理平台
# 仅需 NumPy + FastAPI/Uvicorn；权重为仓库内生成的 .npz，运行时不联网。
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    WEIGHTS_DIR=/app/weights \
    CONFIG_DIR=/app/config \
    REGISTRY_PATH=/app/config/adapters.json \
    MODEL_CONFIG_PATH=/app/config/model_config.json \
    EXAMPLE_FILE=/app/examples/mixed_batch.txt

WORKDIR /app

# 先装依赖，利用 Docker 层缓存
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/requirements.txt

# 拷贝应用与产物（权重/配置/示例同时通过 compose 只读挂载，便于替换权重）
COPY app /app/app
COPY config /app/config
COPY weights /app/weights
COPY examples /app/examples
COPY scripts /app/scripts

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=4s --start-period=8s --retries=5 \
    CMD python -c "import urllib.request,sys; r=urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3); sys.exit(0 if r.status==200 else 1)"

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
