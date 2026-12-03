# 多产线缺陷分类 LoRA 推理平台（FastAPI + NumPy + Docker Compose）

不同产线共用**同一个**缺陷分类底模（固定 NumPy 线性分类头），每条产线挂自己的 LoRA
权重。推理运维在网页文本框里粘贴多行「产线名 + 特征向量」，一次提交整批；服务保证：

- **每个提交批次底模只做一次前向**：本批所有有效行堆叠成一个矩阵，一次 `X @ W0.T + b0`；
- **服务内存中同一时刻最多保留一套 LoRA 权重**：`AdapterManager` 只有一个驻留槽，
  换线即淘汰，加载/驻留/计算在同一把锁内完成，两个批次同时提交也不会共存两套适配器；
- **按原行序返回分数**，批量计算与逐行单跑数学等价（实测最大 logits 偏差 ~3.6e-15）；
- **权重读不到 / 损坏 / 形状不对时，只把依赖该适配器的产线行标为失败**，其他行正常出分；
  粘贴格式错误同样逐行隔离；
- 页面实时显示**本批底模前向次数、本批适配器加载次数**，以及服务累计计数和当前单槽驻留的 LoRA；
- 仓库自带 **两套不同秩的可用权重（r=2、r=8）和一套坏权重（A/B 秩不一致）**，
  另含未注册产线、维度错误行的混合示例，可直接试跑。

## 目录结构

```
/workspace
├── app/
│   ├── main.py              # FastAPI 路由：/、/api/health、/api/state、/api/example、
│   │                        #   POST /api/predict/text（粘贴文本）、POST /api/predict（JSON）
│   ├── engine.py            # NumPy 底模 BaseHead、LoRA Adapter、单槽 AdapterManager、
│   │                        #   Stats 计数、InferenceService 批处理编排与行级失败隔离
│   ├── parsing.py           # 多行粘贴解析（逗号/空格/制表符/分号分隔，逐行容错）
│   ├── config.py            # 路径/端口/上限，全部可用环境变量覆盖
│   └── static/index.html    # 单页网页（原生 HTML/CSS/JS，无外部 CDN，离线可用）
├── config/
│   ├── model_config.json    # D=16、C=4、类别名（normal/scratch/dent/stain + 中文）
│   └── adapters.json        # 产线 -> LoRA 权重文件注册表（含中文说明）
├── weights/
│   ├── base_head.npz                # 共享固定线性分类头 W0(4,16)+b0(4)
│   ├── lora_smt_a1_r2.npz           # SMT-A1 可用 LoRA，秩 r=2
│   ├── lora_assy_b2_r8.npz          # ASSY-B2 可用 LoRA，秩 r=8（不同秩）
│   └── lora_pack_c3_bad.npz         # PACK-C3 坏权重：A(2,16) 与 B(4,3) 秩不一致
├── examples/mixed_batch.txt         # 8 行混合示例（5 好行 / 坏权重 / 未注册 / 维度错）
├── scripts/
│   ├── generate_weights.py          # 固定种子重新生成全部权重与示例
│   └── verify.py                     # 交付核对：73 项检查（一致性/隔离/并发/HTTP）
├── reports/                          # 验证产物（verify-output.txt 为完整实测日志）
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore / .gitignore
└── README.md
```

## 用 Docker Compose 启动（推荐）

```bash
# 在项目根目录（含 docker-compose.yml）
docker compose up --build
# 浏览器打开 http://localhost:8000
# 停止： docker compose down
```

- 镜像内已 COPY 全部代码与权重；`docker-compose.yml` 额外把 `./weights`、`./config`、
  `./examples` 以**只读挂载**进容器，替换权重或改 `adapters.json` 后
  `docker compose restart`（或 `up -d`）即可生效，无需重建镜像。
- 容器内置 `HEALTHCHECK`（探测 `/api/health`），`docker compose ps` 可看健康状态。
- 端口默认 `8000:8000`，可用 compose 的 ports 映射改宿主端口。

## 本地直接运行（无 Docker 时）

```bash
python3 -m pip install -r requirements.txt        # 仅 numpy / fastapi / uvicorn
python3 scripts/generate_weights.py                  # 权重已随仓提供，一般无需重跑
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
# 打开 http://127.0.0.1:8000
```

## 网页使用

1. 打开页面，顶部五张卡片显示：**本批底模前向次数**、**本批适配器加载次数**、
   服务累计底模前向、累计 LoRA 加载/失败、当前单槽驻留的产线与秩（每 4 秒自动刷新 `/api/state`）。
2. 点「填入混合示例」载入 `examples/mixed_batch.txt`，或直接粘贴自己的多行数据。
3. 点「提交推理」（或 `Ctrl/Cmd+Enter`）。结果表按原行序给出：状态、预测类别（中文+英文）、
   置信度条、四类概率迷你条、所用 LoRA 秩/文件/加载状态、失败原因；下方可展开完整 JSON。

粘贴格式（每行一条，产线名在前，恰好 16 个浮点数）：

```text
SMT-A1,0.12,-0.34,0.56,...,0.78
ASSY-B2 0.11 -0.22 0.33 ... -0.05
贴片一线: 0.1, 0.2, ..., 0.3
# 这是注释行，空行忽略
```

支持逗号、空格、制表符、分号、冒号作为分隔；中文产线名也可（需在 `config/adapters.json`
注册同一名字）。

## API

```bash
# 文本批量（网页用的就是这个）
curl -X POST http://localhost:8000/api/predict/text \
  -H 'Content-Type: application/json' \
  -d '{"text":"SMT-A1,0.1,0.2,...（16 维）\nPACK-C3,0.1,0.2,..."}'

# 结构化 JSON 批量
curl -X POST http://localhost:8000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"rows":[{"line":"SMT-A1","features":[0.1,...,0.1]}]}'

curl http://localhost:8000/api/state      # 计数、单槽驻留、注册表与文件存在性
curl http://localhost:8000/api/example     # 混合示例文本
curl http://localhost:8000/api/health
```

响应关键字段：`base_forward_count`（本批恒为 1，除非没有任何有效行则为 0）、
`adapter_load_count`（本批实际成功读盘加载的适配器数；命中单槽驻留不计）、
`adapter_load_failures`、`adapter_events`（每个产线分组的 loaded/resident_hit/failed 与原因）、
`rows[]`（严格按输入序，含 `ok/predicted/predicted_zh/score/probs/logits/adapter/error_code/error`）、
`counters`（进程级累计）、`resident`（当前唯一驻留适配器）。

错误码：`PARSE_LINE_NAME_MISSING`、`PARSE_NO_VALUES`、`PARSE_INVALID_NUMBER`、
`PARSE_DIM_MISMATCH`、`ADAPTER_NOT_CONFIGURED`、`ADAPTER_NOT_FOUND`、
`ADAPTER_UNREADABLE`、`ADAPTER_SHAPE`。空文本/超大批次返回 HTTP 400/413；
底模本身缺失属服务级故障（启动即失败或健康检查异常），因为它是所有行的共同依赖。

## 模型与一致性口径

```
z0   = X @ W0.T + b0                         # 共享固定线性分类头，整批一次
Δz_l = (alpha / r) * (X_l @ A_l.T) @ B_l.T  # 产线 l 的 LoRA 低秩增量
z    = z0(对应行) + Δz_l
p    = softmax(z)
```

- 两套好权重：`SMT-A1` r=2（A 2×16、B 4×2，α=2，scale=1）；
  `ASSY-B2` r=8（A 8×16、B 4×8，α=8，scale=1）。
- 坏权重 `PACK-C3`：A 为 2×16、B 为 4×3，`A.shape[0] != B.shape[1]`，
  服务加载时校验拒绝并返回 `ADAPTER_SHAPE`，只失败 `PACK-C3` 的行。
- 一致性验证用磁盘上的原始 npz 独立复算 gold，并与 `predict_single` 单行路径对比：
  14 行随机混合批最大 logits 绝对差 **3.55e-15**、最大概率差 **3.05e-16**
  （不同矩阵形状走 BLAS 的浮点舍入量级），即“分数与各自单跑一致”。

## 实测结果（交付前核对）

运行 `python3 scripts/verify.py`（自动在 127.0.0.1:8765 拉起真实 uvicorn 子进程，
结束后关闭；完整日志见 `reports/verify-output.txt`）：

- **73 项检查全部 PASS，退出码 0**；
- 第 1 段 进程内批量 vs 磁盘 gold / 单行路径：14 行（r2+r8 交错）全部一致，偏差机器精度；
- 第 2 段 随仓混合示例：8 行 → 5 成功 / 3 失败，失败精确落在
  `#4 PACK-C3 ADAPTER_SHAPE`、`#7 UNKNOWN-D9 ADAPTER_NOT_CONFIGURED`、
  `#8 SMT-A1 PARSE_DIM_MISMATCH`；本批 `base_forward_count=1`、`adapter_load_count=2`；
- 第 3 段 临时注册表覆盖**文件缺失 / 内容损坏 / 形状错误**三种坏权重，
  同批好权重（r=3 临时适配器）两行仍成功且分数与 gold 一致；坏加载不污染单槽驻留；
- 第 4 段 单槽淘汰/驻留命中语义 + **8 线程并发 8 个混合批**：
  采样器观测槽位恒为 `{1}`；给加载器加 30ms 窗口的 spy 测得最大并发加载数 = 1
  （锁串行）；8 批所有行成功、每批 `base_forward_count=1`；
- 第 5 段 真实 HTTP 端到端：页面 200、health/state/example 正常；curl/urllib 混合批、
  12 行随机批（Δ≤3.55e-15）、JSON API 行级隔离全部通过；
  **4 个 HTTP 批次用线程池同时提交**，全部 200 且行全成功，
  服务累计 `base_forwards_total` 恰好 +4（每批一次），并发批次分数仍与单跑一致；
- 另在文档约定的 8000 端口手动 `uvicorn` + `curl` 复跑混合批，输出与上面一致
  （示例响应存档 `reports/mixed_batch_response.json`，服务日志 `reports/uvicorn-verify.log`）。

## 未完成项 / 限制（如实说明）

1. **本沙箱内没有 Docker CLI 与 Docker 守护进程，也没有 root/sudo**，
   因此 `docker compose up --build` 未能在这个环境里真实执行；
   已完成的等价验证是：用同一 `app.main:app` 在本机以 uvicorn 真实启动并跑完
   全部 HTTP/并发核对，`docker-compose.yml` 已通过 YAML 解析，Dockerfile 基于
   `python:3.11-slim` 且依赖（numpy/fastapi/uvicorn 精确版本）已在同版本 Python 3.11
   环境实际安装并运行。在带 Docker 的交付环境执行 `docker compose up --build` 即可。
2. 权重是 `scripts/generate_weights.py` 用固定种子生成的**确定性演示权重**
   （随机线性头 + 随机 LoRA），用于完整验证机制与数值一致性，不是真实产线训练产物；
   接入真实模型时替换 `weights/` 与 `config/adapters.json`（保持 D/C 与 npz 键名
   `A/B/alpha` 约定，或调整 `app/engine.py` 校验）即可。
3. 未做真实浏览器的视觉/点击自动化（环境无浏览器）；内联 JS 已通过 `node --check`
   语法校验，前后端数据契约由 73 项脚本覆盖，但页面像素级表现未截图核对。
4. 服务为单进程、同步 FastAPI 端点跑在 anyio 线程池 + 进程内锁，面向内网运维小批量；
   单槽驻留是“内存最多一套 LoRA”的直接实现，并发跨线交错时旧适配器会被淘汰、
   后续可能重新读盘（所以并发下各批 `adapter_load_count` 会随调度变化，
   最终归档实测为 `[2, 0, 1, 0]`，另一次运行为 `[1, 2, 0, 0]`；
   累计加载数与事件列表完整可审计）。若未来要多副本/高并发，
   需把权重放共享存储并引入带 LRU 的加载层或独立适配器服务。
5. 未加鉴权、审计持久化与指标导出（Prometheus）；当前定位是可直接交付的运维工具原型。
6. 按约定未自动创建 git commit；全部交付改动位于工作区（`git status` 可核对）。

## 重新生成权重 / 重跑核对

```bash
python3 scripts/generate_weights.py          # 重建 weights/、config/model_config.json、示例
python3 scripts/verify.py                    # 全量核对（VERIFY_PORT 可改端口）
```
