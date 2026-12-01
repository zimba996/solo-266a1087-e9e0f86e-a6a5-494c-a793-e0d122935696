# 训练试跑 API：激活留存 vs 重算（FastAPI + NumPy）

一个纯 NumPy 实现的小型全连接网络训练试跑服务，用来回答：**少留几层激活能省多少
内存、要多算多少次前向？**

- 网络：输入 → `[全连接 → ReLU → Dropout] × 4` → 全连接 → Softmax 交叉熵
- 共 **5 个权重层**（编号 1..5），层 1..4 为隐藏层（ReLU + inverted dropout），
  层 5 为输出层；优化器为固定学习率 SGD，权重 He 正态初始化、偏置置零
- 所有计算使用 `float64`，相同种子与批次下两种模式结果按位一致

## 两种激活留存模式

| 模式 | 前向留存内容 | 缺失激活如何取得 |
| --- | --- | --- |
| `full` | 全部预激活 `z`、激活 `a` 与 dropout 掩码 | 不需要重算 |
| `checkpoint` | 输入 `a0`、`keep_layers` 指定层的 `a_l` 与 `z_l`（留存层反传所需的前向状态），以及全部 dropout 掩码 | 反传时从前面**最近的留存层**输出开始重算；没有留存层就从网络输入开始 |

约定与口径：

- **重算次数**：每执行一层计一次。每个未留存层每批恰好重算一次，因此每批重算
  次数 = `5 − len(keep_layers)`；返回值为跨所有批次的累计值。
- **重算暂存**：重算产生的临时激活只在当前段内存活，段末立即释放，但其字节数
  计入峰值统计。
- **字节峰值**：仅统计**激活与 dropout 掩码**两类张量（含输入、含重算暂存），
  权重、偏置、梯度、优化器状态不计入；峰值取整个训练过程中的最大值，不回落。
- **随机序列**：权重初始化与所有 dropout 掩码共用一个
  `numpy.random.Generator`；掩码在每批首次前向时按层顺序一次性抽取，重算只
  复用已生成的掩码、**绝不重新抽样**，因此重算不会改变下一批使用的随机序列。

## 启动（Docker Compose）

```bash
docker compose up --build
# 服务监听 http://localhost:8000，交互文档 http://localhost:8000/docs
```

## API

### `POST /train`

请求体：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `seed` | int | 随机种子（同时控制初始化与 dropout 掩码） |
| `batches` | 数组 | 按训练顺序排列的批次，每项含 `x`（`[B, D]` 二维）与 `y`（长度 `B` 的标签） |
| `mode` | string | `full`（默认）或 `checkpoint` |
| `keep_layers` | int 数组 / null | checkpoint 模式留存输出的层号（1..5）；缺省/空数组表示除输入外不留层 |
| `hidden_sizes` | 4 个 int | 四个隐藏层宽度，默认 `[16,16,16,16]` |
| `num_classes` | int / null | 类别数，缺省由标签自动推断 |
| `keep_prob` | float | dropout 保留概率，范围 `(0, 1]`，默认 0.5 |
| `learning_rate` | float | SGD 学习率，默认 0.01 |

响应体：`losses`（逐步损失）、`final_weights`（各层 W/b）、
`peak_activation_bytes`（激活与掩码合计字节峰值）、`recompute_count`（累计重算
次数）、`layer_sizes`。

### `POST /train/compare`

同一份种子与批次同时跑 `full` 与 `checkpoint`，返回两种模式的峰值、重算次数、
`peak_bytes_saved`、`extra_recomputations`，以及逐步损失与最终权重的
**按位一致**判定（`losses_bitwise_equal` / `weights_bitwise_equal`）。

## 后台试跑（full 模式）

同步试跑仍走 `POST /train`；需要「试跑到一半拿现有权重验证」时，使用下面三个
端点。后台试跑只支持 `full` 模式，**单实例同时只允许一项**：已有任务未结束时
再次提交返回 `409`，任务终态后的下一次受理会顶替旧任务，旧编号随即失效（`404`）。

### `POST /train/background` → `202 Accepted`

请求体与 `/train` 相同但不含 `mode`/`keep_layers`（后台固定 full）：
`seed`、`batches`、`hidden_sizes`、`num_classes`、`keep_prob`、`learning_rate`。
立即返回任务编号 `run_id` 与初始快照，训练在独立线程中按提交顺序逐批推进。

### `GET /train/background/{run_id}`

查询当前进度（可重复调用，终态后结果可按编号重复取回，直到被新受理顶替）：

| 字段 | 说明 |
| --- | --- |
| `status` | `running` / `finalizing` / `completed` / `finalized` / `failed` |
| `total_batches` / `completed_batches` | 总批数 / 已确认完成的批数 |
| `losses` | 逐批损失，长度恒等于 `completed_batches` |
| `weights` | 当前权重快照：已完成 k 批时即第 k 批更新后的权重；k=0 时为初始权重 |
| `peak_activation_bytes` / `layer_sizes` | 与 `/train` 同口径 |
| `failed` / `error` | 是否失败及错误信息 |

### `POST /train/background/{run_id}/finalize`

收尾，立即返回**受理时刻**已确认完成的最后一批权重与截至该批的损失：

- 首批尚未完成时返回**初始权重与空损失**；
- 正在计算的当前批，其迟到结果会被丢弃（不提交更新、不登记损失），后续批次不再开跑；
- 某批计算失败时保留最后一份完整结果（首批即失败则为初始权重 + 空损失），
  状态置为 `failed` 并在 `error` 中说明；
- 终态任务重复调用是幂等的，返回同一份终态快照。

后台任务逐批推进的随机序列与数值结果和同步 `/train`（`mode=full`）**按位一致**。

### `GET /health`

健康检查。

## curl 示例

```bash
# 全留存
curl -s localhost:8000/train -H 'Content-Type: application/json' -d '{
  "seed": 42,
  "batches": [
    {"x": [[0.1, -0.2], [0.3, 0.4]], "y": [0, 1]},
    {"x": [[-0.5, 0.2], [0.7, -0.1]], "y": [1, 0]}
  ],
  "mode": "full"
}'

# 只留第 2 层输出，其余反传时重算
curl -s localhost:8000/train -H 'Content-Type: application/json' -d '{
  "seed": 42,
  "batches": [
    {"x": [[0.1, -0.2], [0.3, 0.4]], "y": [0, 1]},
    {"x": [[-0.5, 0.2], [0.7, -0.1]], "y": [1, 0]}
  ],
  "mode": "checkpoint",
  "keep_layers": [2]
}'

# 两种模式一键对比
curl -s localhost:8000/train/compare -H 'Content-Type: application/json' -d '{
  "seed": 42,
  "batches": [
    {"x": [[0.1, -0.2], [0.3, 0.4]], "y": [0, 1]}
  ],
  "keep_layers": [2]
}'
```

后台试跑（受理 → 查询 → 收尾）：

```bash
# 1. 受理（返回 202 与 run_id）
RID=$(curl -s localhost:8000/train/background -H 'Content-Type: application/json' -d '{
  "seed": 42,
  "batches": [
    {"x": [[0.1, -0.2], [0.3, 0.4]], "y": [0, 1]},
    {"x": [[-0.5, 0.2], [0.7, -0.1]], "y": [1, 0]}
  ]
}' | python3 -c 'import sys,json; print(json.load(sys.stdin)["run_id"])')

# 2. 运行中查询已完成批数与逐批损失（可重复调用）
curl -s localhost:8000/train/background/$RID

# 3. 收尾：返回受理时已确认完成的最后一批权重与损失
curl -s -X POST localhost:8000/train/background/$RID/finalize
```

也可不经 HTTP 直接跑引擎对比：

```bash
python examples/run_demo.py --local
python examples/run_demo.py            # 走 HTTP（需先启动服务）
```

后台试跑的完整 API 演示（运行中查询、首批未完成收尾、单实例冲突、失败保留、
与同步口径按位核对）：

```bash
python examples/background_demo.py     # 走 HTTP（需先启动服务）
```

## 本地开发与自测

```bash
pip install -r requirements.txt
pytest                       # 35 个用例：数值一致性、重算计数、RNG、内存口径、API、后台试跑
uvicorn app.main:app --reload
```

## 目录结构

```
app/
  main.py        FastAPI 路由与请求/响应模型（含后台试跑三个端点）
  model.py       网络前向/反传、full 与 checkpoint 两条训练路径、逐批训练器 FullTrainer
  memory.py      激活与掩码的字节峰值跟踪器
  background.py  full 模式后台试跑单例管理器（线程、状态机、收尾与失败语义）
examples/
  run_demo.py        HTTP / 本地两种试跑方式
  background_demo.py 后台试跑 API 全流程演示
tests/         引擎、API 与后台试跑测试
Dockerfile, docker-compose.yml, requirements.txt
```
