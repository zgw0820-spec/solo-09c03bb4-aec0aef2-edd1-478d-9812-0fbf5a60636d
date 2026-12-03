# 多产线缺陷分类 LoRA 推理平台（FastAPI + NumPy + Docker Compose）

不同产线共用**同一个**缺陷分类底模（固定 NumPy 线性分类头），每条产线挂自己的 LoRA
权重。推理运维在网页文本框里粘贴多行「产线名 + 特征向量」，一次提交整批；服务保证：

- **每个提交批次底模只做一次前向**：本批所有有效行堆叠成一个矩阵，一次 `X @ W0.T + b0`；
- **换入过程不叠加占用、单槽不变量在每个时刻成立**：`AdapterManager` 只有一个驻留槽，
  换入走「① 固定 64 KiB 块流式预检（CRC + NPY 头形状/alpha，不分配秩相关数组）→
  ② 校验通过后腾空旧槽、释放旧 A/B 的最后引用 → ③ 固定块流式解包新 A/B 到规范
  float64 矩阵 → ④ 原子提交唯一槽位」。解包/暂存缓冲大小固定、**不随秩增长**；
  即使 8 线程并发批次交错，锁内串行换入，进程内完整 A/B 集合至多一套；
- **换入失败绝不污染当前槽**：新权重文件缺失 / ZIP 归档损坏 / 矩阵形状不符都在
  ① 预检阶段抛出并只把依赖该适配器的行标失败，旧适配器原样驻留——**即使旧权重的
  源文件已被移走**，原产线再次提交同样特征仍命中内存中的原权重、得到逐位一致的原分数；
- **按原行序返回分数**，批量计算与逐行单跑数学等价（实测最大 logits 偏差 ~3.6e-15）；
- **权重读不到 / 损坏 / 形状不对时，只把依赖该适配器的产线行标为失败**，其他行正常出分；
  粘贴格式错误同样逐行隔离；
- 页面实时显示**本批底模前向次数、本批适配器加载次数**、服务累计计数、当前单槽驻留的
  LoRA 与**换入阶段遥测**（提交期间每 120ms 轮询 `/api/swap-status`，卡片显示
  `旧线 → 新线 换入中（校验/解包/提交）`）；
- 仓库自带 **两套不同秩的可用权重（r=2、r=8）和一套坏权重（A/B 秩不一致）**，
  另含未注册产线、维度错误行的混合示例，可直接试跑。

## 目录结构

```
/workspace
├── app/
│   ├── main.py              # FastAPI 路由：/、/api/health、/api/state、/api/swap-status、
│   │                        #   /api/example、POST /api/predict/text、POST /api/predict
│   ├── engine.py            # NumPy 底模 BaseHead、LoRA Adapter、单槽 AdapterManager
│   │                        #   （两阶段换入：probe→detach→流式 materialize→commit）、
│   │                        #   Stats 计数、InferenceService 批处理编排与行级失败隔离
│   ├── weights_io.py        # NPZ/NPY 流式解包器：64KiB 固定块、NPY 头安全解析（无 pickle）、
│   │                        #   CRC 预检；额外缓冲不随秩增长，输出与 np.load 逐位一致
│   ├── parsing.py           # 多行粘贴解析（逗号/空格/制表符/分号分隔，逐行容错）
│   ├── config.py            # 路径/端口/上限，全部可用环境变量覆盖
│   └── static/index.html    # 单页网页（原生 HTML/CSS/JS，无外部 CDN，离线可用；含换入遥测）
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
│   ├── verify.py                    # 交付核对：73 项检查（一致性/隔离/并发/HTTP）
│   └── verify_swap.py               # 换入修复专项：59 项检查（三态坏权重/移走源文件命中/
│                                    #   r=20000 大秩切换占用实测/真实 uvicorn HTTP）
├── reports/                          # 验证产物（verify-output.txt、swap-fix-verify.txt、
│                                    #   swap-mem-probe.json、swap-live-8000.txt 等实测日志）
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
   服务累计底模前向、累计 LoRA 加载/失败/换线、当前单槽驻留的产线与秩（每 4 秒自动刷新
   `/api/state`；提交期间另以 120ms 轮询 `/api/swap-status`，换线瞬间驻留卡片会显示
   琥珀色脉冲的 `旧线 → 新线 换入中` 与当前阶段/槽位字节/固定解包块大小）。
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

curl http://localhost:8000/api/state      # 计数、单槽驻留、换入遥测、注册表与文件存在性
curl http://localhost:8000/api/swap-status  # 无锁换入实时遥测（阶段/槽位字节/固定块大小）
curl http://localhost:8000/api/example     # 混合示例文本
curl http://localhost:8000/api/health
```

响应关键字段：`base_forward_count`（本批恒为 1，除非没有任何有效行则为 0）、
`adapter_load_count`（本批实际成功读盘加载的适配器数；命中单槽驻留不计）、
`adapter_load_failures`、`adapter_events`（每个产线分组的 loaded/resident_hit/failed 与原因；
换线事件额外带 `swap_from`（上一驻留产线）、`swapped`、`swap_phase`、`rollback`
（预检失败为 `resident_untouched`）、`unpack_chunk_bytes` 与 `load_report`
（流式解包块数/规范矩阵字节））、
`rows[]`（严格按输入序，含 `ok/predicted/predicted_zh/score/probs/logits/adapter/error_code/error`）、
`counters`（进程级累计，含新增 `adapter_swaps_total`）、`resident`（当前唯一驻留适配器，
含 `resident_A_bytes/resident_B_bytes/slot_weight_bytes/swap/unpack_chunk_bytes/max_complete_weight_sets`）。
`/api/swap-status` 不获取管理器锁，换入进行中也立即返回
`{swap_active, swap:{from_line,to_line,phase}, resident_line, slot_weight_bytes, unpack_chunk_bytes}`，
`phase` 取值 `probe`（流式校验）/`materialize`（固定块解包）。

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

## 换入过程修复（本次改动）

### 修复前的问题

旧 `AdapterManager.apply` 虽然只有一个逻辑槽且全程持锁，但换线时是**先把新线 A/B
两套数组完整读入内存，最后才执行 `self._resident = adapter`**：在加载窗口内旧驻留
Adapter 与新 Adapter 的完整 A/B 同时存活，峰值占用两套权重；而 `/api/state` 的单槽
快照在赋值完成前一直报告旧线，页面卡片始终只显示“一个槽在用”，与真实占用不符。
解包直接走 `np.load`，也没有显式的预检/提交边界与换入遥测。

### 修复内容

1. **新增 `app/weights_io.py` 流式 NPZ/NPY 读取器**：直接解析 ZIP 成员与 NPY 头
   （`ast.literal_eval` 解析头字典，**不使用 pickle**，object dtype 拒绝），
   `testzip()` 全量 CRC 校验；A/B 载荷按**固定 64 KiB 块**流式读入预先分配的
   float64 规范矩阵，逐块完成端序/类型转换。除“新适配器自己的一套 A/B”（随秩增长、
   换入后必须驻留）外，解包/暂存缓冲只有固定读块与 NPY 头，**大小不随秩增长**；
   读取结果与 `np.load` 逐位一致（59 项专项核对中的 A 段验证）。
2. **`AdapterManager` 换入改为三阶段提交**（`app/engine.py`）：
   - `probe`：只做存在性/CRC/形状/alpha 校验，不分配秩相关数组；缺失→
     `ADAPTER_NOT_FOUND`、损坏→`ADAPTER_UNREADABLE`、形状不符→`ADAPTER_SHAPE`，
     全部在此阶段失败，**当前驻留槽一字节都不动**（事件标记
     `rollback=resident_untouched`）；
   - `detach + materialize`：预检通过后把 `_resident` 置空并 `del` 掉 `apply`
     栈帧里的旧 Adapter 强引用（旧 A/B 立即释放），随后才用固定块解包新 A/B；
   - `commit`：新 Adapter 原子写入唯一槽位，再计算增量。阶段 2 万一解包失败还有
     从注册表重装旧线的兜底回滚。
   所有迁移仍在同一把锁内串行，并发批次不会交错换入。
3. **可观测性与页面**：新增无锁 `GET /api/swap-status`（阶段/槽位字节/块大小）；
   `/api/state` 的 `resident` 增加 `resident_A_bytes/resident_B_bytes/
   slot_weight_bytes/swap/unpack_chunk_bytes/max_complete_weight_sets/
   last_load_report`；`counters` 增加 `adapter_swaps_total`；换线事件增加
   `swap_from/swapped/swap_phase/rollback/load_report`。网页驻留卡片在换入期间
   显示琥珀色脉冲的 `旧线 → 新线 换入中（校验/解包/提交）`，提交期间每 120ms
   轮询遥测；结果事件条显示 `SMT-A1 → ASSY-B2 换入 r=8` 箭头。
4. **格式与接口不变**：权重仍是仓库内 `.npz`（`np.savez` 约定的 `A/B/alpha/...`
   键），`POST /api/predict/text`、`POST /api/predict`、`/api/state` 等接口的
   请求与既有响应字段全部保留（仅增量字段），Docker Compose / Dockerfile /
   requirements 未改动。
5. **新增 `scripts/verify_swap.py`（59 项专项核对）**，并复跑原 `scripts/verify.py`
   （73 项）确认无回归。

## 实测结果（交付前核对）

### 既有契约回归：`python3 scripts/verify.py`

自动在 127.0.0.1:8765 拉起真实 uvicorn 子进程（完整日志 `reports/verify-output.txt`）：

- **73 项检查全部 PASS，退出码 0**（修复后最终代码复跑）；
- 第 1 段 进程内批量 vs 磁盘 gold / 单行路径：14 行（r2+r8 交错）全部一致，
  最大 logits 偏差 **3.553e-15**、最大概率偏差 **3.053e-16**；
- 第 2 段 随仓混合示例：8 行 → 5 成功 / 3 失败，失败精确落在
  `#4 PACK-C3 ADAPTER_SHAPE`、`#7 UNKNOWN-D9 ADAPTER_NOT_CONFIGURED`、
  `#8 SMT-A1 PARSE_DIM_MISMATCH`；`base_forward_count=1`、`adapter_load_count=2`；
- 第 3 段 临时注册表覆盖**文件缺失 / 内容损坏 / 形状错误**三种坏权重，
  同批好权重两行仍成功且分数与 gold 一致；坏加载不污染单槽驻留；
- 第 4 段 单槽淘汰/驻留命中 + **8 线程并发 8 个混合批**：槽位采样恒为 `{1}`、
  spy 测得最大并发加载数 = 1、所有行成功、每批底模前向 1 次；
- 第 5 段 真实 HTTP 端到端（页面/health/state/example、混合批、12 行随机批、
  JSON 行级隔离、**4 个 HTTP 批次并发**累计底模前向恰好 +4）全部通过。

### 换入专项：`python3 scripts/verify_swap.py`（**59 项全部 PASS，退出码 0**）

完整日志 `reports/swap-fix-verify.txt`，大秩探针原始数据
`reports/swap-mem-probe.json`，8000 端口真实服务转录
`reports/swap-live-8000.txt`：

- **A 解包器**：r=2 / r=8 / r=20000 三套权重流式读取与 `np.load` **逐位一致**；
  读块恒为 65536 B（`chunk_elements=8192`），不随秩变化；规范 A/B 字节数精确等于
  `r·16·8 + 4·r·8`（r=20000 时 3,200,000 B ≈ 3.05 MiB/套）；损坏字节与缺失文件
  分别映射 `unreadable` / `not_found`。
- **B 移走原源文件 + 三类坏换入（进程内）**：临时根中 OLD-LINE(r2) 首跑成功后
  把 `old_r2.npz` 移走；同批提交 `OLD + MISS(缺失) + CORRUPT(损坏) + SHAPE(形状)
  + OLD`：两行 OLD 成功且 logits 对移走前 gold 最大差 **8.88e-16**；三个坏目标
  分别得到 `ADAPTER_NOT_FOUND / ADAPTER_UNREADABLE / ADAPTER_SHAPE`；事件均带
  `swap_from=OLD-LINE, swap_phase=probe, rollback=resident_untouched`；
  批后驻留仍是 OLD-LINE（320 B）；再次单独提交 OLD 为 `resident_hit`，
  `adapter_loads_total` 不增、`resident_hits_total` +1，`predict_single` 概率一致。
- **C 正常换线**：OLD(r2) → SWAP-OK(r8) 分数与 gold 差 0；事件
  `swap_from=OLD-LINE/swapped=true`；`adapter_swaps_total` 累计；切回 OLD 正常。
- **D 切换中的权重占用（独立探针进程 + 0.5ms 采样 + gc/RSS 观测，r=2→r=20000）**：
  - 确定性采样到 `phase=materialize, slot_weight_bytes=0` 的**腾空窗口**
    （旧槽已释放、新矩阵尚未分配）；
  - 采样期槽位记账字节峰值 = **3,200,000（恰好一套新权重）**；旧实现同路径会是
    `320 + 3,200,000 = 3,200,320`；
  - `gc.get_objects()` 扫描到的 Adapter 权重字节峰值 = 3,200,000、同时存活
    Adapter 实例峰值 = **1**；换入完成后旧 Adapter 的 `weakref` 已失效
    （管理器与 `apply` 栈帧均无残留引用）；
  - 进程 RSS 最近两次稳定运行分别为 41,288→45,032 kB（峰值增量 3,744 kB）与
    40,760→44,616 kB（增量 3,856 kB，见 `reports/swap-mem-probe.json`），
    均小于“一套新权重 + 8 MiB 运行时余量”预算 11,317 kB；
  - 阶段事件序列完整：`swap_begin → slot_detached → swap_committed`；
    大秩换入行分数与 gold 差 **0**。
- **E 真实 uvicorn HTTP（临时根 + 环境变量，端口 8767）**：页面 200 且含新换入
  文案；`/api/swap-status` 字段齐全；在服务运行中移走 OLD 权重文件后，混合批中
  OLD 行驻留命中、三类坏换入行码精确、批后 `resident=OLD-LINE`；移走后 HTTP 再
  提交 OLD 仍 `resident_hit` 且分数与 gold 一致；随后正常换入 SWAP-OK(r8) 成功、
  事件带 `swap_from=OLD-LINE`，`/api/state` 新字段与 `adapter_swaps_total` 正确。
- **默认 8000 端口真实服务（Dockerfile 同款 CMD、仓库自带权重/配置）**：
  以 `python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000` 启动后，
  按网页操作顺序实测：SMT-A1 首跑 `score=0.989292`（r2 loaded）→ ASSY-B2 换入
  `score=0.990570`，事件明确带 `swap_from=SMT-A1`；「填入混合示例」提交后
  8 行 5 成 3 败、失败行码与归档基线完全一致，成功行分数与
  `reports/mixed_batch_response.json` 存档一致。随后在**真实 `weights/` 目录**
  把 `lora_smt_a1_r2.npz` 移到 `/tmp` 备份：SMT+PACK 同批中 SMT 为
  `resident_hit`（logits 对移走前最大差 **1.39e-16**），PACK-C3 仍报
  `ADAPTER_SHAPE`（`rollback=resident_untouched`）；再提交同一 SMT 特征，
  logits/probs 对原分数差 **0.000e+00**；恢复文件后 `md5` 与 git HEAD 中
  blob 完全一致（`7854ee8d599414ad1c4666dbaa11a363`），服务日志无 traceback
  （`reports/swap-live-8000.log`）。

## 未完成项 / 限制（如实说明）

1. **本沙箱内没有 Docker CLI/守护进程，也没有 root/sudo 与容器能力**
   （`CapEff=0`、`unshare -Urn` 被拒、无 `newuidmap`、无 `/var/run/docker.sock`），
   因此无法在此环境真实执行 `docker compose up --build`；`docker-compose.yml`
   已通过 YAML 解析（内容未改动，与基线一致），依赖 `numpy==2.4.6 /
   fastapi==0.165.0 / uvicorn[standard]==0.55.0` 已在同版本 Python 3.11.2
   实际安装运行。本次全部端到端实测使用的就是 Dockerfile 的同一条 CMD
   （`python -m uvicorn app.main:app --host 0.0.0.0 --port 8000`）与同一套
   `app.main:app`；在带 Docker 的交付环境执行 `docker compose up --build`
   （建议加 `--build` 以包含本次新增的 `app/weights_io.py` 与
   `scripts/verify_swap.py`）即可在 http://localhost:8000 复现上述全部结果。
2. 权重是 `scripts/generate_weights.py` 用固定种子生成的**确定性演示权重**
   （随机线性头 + 随机 LoRA），用于完整验证机制与数值一致性，不是真实产线训练产物；
   接入真实模型时替换 `weights/` 与 `config/adapters.json`（保持 D/C 与 npz 键名
   `A/B/alpha` 约定；新读取器同时兼容 float32/整数 dtype 与 Fortran 序，
   object/pickle 会被拒绝）即可。
3. 未做真实浏览器的视觉/点击自动化（环境无浏览器）；内联 JS 已通过 `node --check`
   语法校验，页面数据契约由 73+59 项脚本（含真实 HTTP）覆盖，但页面像素级表现、
   120ms 换入脉冲在真实浏览器中的肉眼效果未截图核对（换入对小权重是亚毫秒级，
   大秩/慢盘时遥测窗口才明显）。
4. 服务为单进程、同步 FastAPI 端点跑在 anyio 线程池 + 进程内锁，面向内网运维小批量；
   换入临界区串行意味着并发跨线交错时仍可能重复读盘（加载次数随调度变化，
   事件列表/累计计数完整可审计），但内存不变量（至多一套完整 A/B、固定块暂存）
   已由专项探针在 r=20000 与 8 线程并发下验证。若未来要多副本/高并发，
   需把权重放共享存储并引入带 LRU 的加载层或独立适配器服务。
5. 未加鉴权、审计持久化与指标导出（Prometheus）；当前定位是可直接交付的运维工具原型。
6. 按约定未自动创建 git commit；全部交付改动位于工作区（`git diff HEAD --stat`
   可核对；注意本环境 git 索引原本处于“全部文件暂存删除 + 工作区未跟踪”的归档状态，
   我没有改动索引或提交）。

## 重新生成权重 / 重跑核对

```bash
python3 scripts/generate_weights.py          # 重建 weights/、config/model_config.json、示例
python3 scripts/verify.py                    # 既有契约：73 项（VERIFY_PORT 可改端口）
python3 scripts/verify_swap.py              # 换入修复专项：59 项（SWAP_VERIFY_PORT 可改端口）
```
