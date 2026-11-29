# Resumable Token Inference with Shared Prompt Cache

单进程 FastAPI 推理服务，内置一个小模型（词级 bigram 马尔可夫链，无需外部权重），支持：

- **断线重连后续传**：每次读取都从首个未确认词元开始按序返回，客户端按序号累计确认；
- **同提示词共享词元缓存**：批量提交相同提示词时，会话复用模型产出。缓存命中零步进，多个会话
  同时需要同一个新词元时模型只推进一次；缓存有界，淘汰后由落后会话确定性补算，序号与内容
  和独立运行完全一致。

## 快速开始

```bash
docker compose up --build
# 打开 http://localhost:8000/docs  （Swagger UI 交互演示）
```

本地开发（不用 Docker）：

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --reload
# 测试：.venv/bin/python -m pytest
# 重连演示：python3 examples/reconnect_demo.py
# 共享/淘汰演示：python3 examples/cache_sharing_demo.py
```

## 协议

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/v1/generations` | 创建会话（幂等）。客户端可自带 `request_id`；同 id 同参数重复创建返回原会话（重连重挂），同 id 不同参数返回 409 |
| GET | `/v1/generations/{id}` | 查看进度：`generated_seq / returned_seq / acked_seq / unacked / status` 及缓存与步进计数 |
| GET | `/v1/generations/{id}/tokens?wait=N` | 从**首个未确认词元**开始按序返回；`wait>0` 时长轮询 |
| POST | `/v1/generations/{id}/ack` | 累计确认 `{upto_seq}`；重复/过期确认是幂等 no-op；越过已返回范围返回 409 |
| DELETE | `/v1/generations/{id}` | 删除会话，并从其提示词的共享缓存中摘除 |
| GET | `/v1/cache-stats` | 各提示词缓存与全局**模型实际步进次数**（含补算） |

### 序号与确认语义

- 词元序号从 1 开始；服务端为每个会话维护：
  `acked_seq ≤ returned_seq ≤ generated_seq ≤ max_tokens`
- **读**：返回 `[acked_seq+1, generated_seq]`，并把 `returned_seq` 推进到 `generated_seq`。
  未确认的词元会在下次读取时原样重发 —— 这就是断线重连的恢复机制。
- **确认**：`upto_seq ≤ acked_seq` → 200 no-op（沿用当前进度）；
  `acked_seq < upto_seq ≤ returned_seq` → 推进；
  `upto_seq > returned_seq` → 409 拒绝。
- **窗口**：每条请求的未确认词元上限 `max_unacked`（默认 `DEFAULT_WINDOW=16`）。
  未确认数达到上限 → 该请求状态变为 `paused`，生成挂起；确认腾出空间后自动从暂停处继续。
  每条请求一个独立的 asyncio 任务，暂停互不影响——**快会话无需等待慢会话确认**。

## 同提示词共享缓存

相同 `prompt` 的会话挂到同一个 `PromptCache`（按提示词分桶）。模型对同一提示词是确定性的
（提示词决定起始上下文与随机种子），因此同序号词元在任何会话中都相同，可安全共享。

取词元（位置 `pos`）有三种来源：

| 来源 | 条件 | 模型步进 | 说明 |
|---|---|---|---|
| `hit` 命中 | 该词元仍在缓存中 | 0 | 直接取用，不推进模型 |
| `produced` 产出 | 到达缓存前沿，由抢到锁的会话推进一次 | 1 | 并发会话在锁内串行化，同一新词元**只推进一次**，其余命中 |
| `recompute` 补算 | 位置已被淘汰（`pos ≤ base_seq`） | `pos` | 用新的确定性流从头重放到该位置；序号、内容与独立运行一致 |

- **有界与淘汰**：每个提示词缓存最多保留 `PROMPT_CACHE_CAP` 个词元；前沿越过容量后，最旧的
  词元被滑动淘汰，`base_seq` 前移。每个会话仍保留自己的完整缓冲，所以已确认/已读词元不受淘汰影响。
- **慢会话续跑**：落后会话所需词元被淘汰后，按需补算，从其原进度接着生成；补算只发生在该会话
  自己的生成任务里，不阻塞任何其他会话（补算在缓存锁内完成但为纯内存确定性运算）。
- **生命周期**：会话**完成**时仍占用缓存（同提示词可能还有会话在生成）；当该提示词的最后一个
  会话被 `DELETE`（或服务关停）时缓存才释放，累计计数并入全局。之后同提示词新建会话会得到一个
  全新缓存，并再次产出完全相同的确定性序列。
- **步进统计**：`GET /v1/cache-stats` 返回每个缓存与全局的
  `produced_steps`（前沿推进）、`recompute_steps`（补算推进）、`recompute_tokens`（补算词元数）、
  `cache_hits`（零步进命中数）与 `model_steps = produced_steps + recompute_steps`，
  即**模型实际步进次数，补算也计入**。会话级同样字段在创建/查看/读响应中返回。

> 模拟推理延迟 `TOKEN_DELAY_MS` 只在「产出」新前沿词元时支付一次（在缓存锁外），命中与补算不
> 额外睡眠，因此一个批量的墙钟时间近似于单条流，而非 N 条独立流之和。

### 典型流程（curl）

```bash
# 1. 两个相同提示词的会话
curl -X POST localhost:8000/v1/generations -H 'Content-Type: application/json' -d \
  '{"request_id":"a","prompt":"the system keeps a journal","max_tokens":12}'
curl -X POST localhost:8000/v1/generations -H 'Content-Type: application/json' -d \
  '{"request_id":"b","prompt":"the system keeps a journal","max_tokens":12}'

# 2. 各自读取/确认；两流同序号词元相同，模型只推进 12 次
curl 'localhost:8000/v1/generations/a/tokens?wait=5'
curl 'localhost:8000/v1/generations/b/tokens?wait=5'

# 3. 查看真实步进（含补算）
curl localhost:8000/v1/cache-stats

# 4. 删除最后一个会话后缓存释放
curl -X DELETE localhost:8000/v1/generations/a
curl -X DELETE localhost:8000/v1/generations/b
```

## 配置（环境变量）

| 变量 | 默认 | 说明 |
|---|---|---|
| `TOKEN_DELAY_MS` | 100 | 每词元模拟推理耗时，便于观察暂停/恢复与共享效果 |
| `DEFAULT_WINDOW` | 16 | 默认未确认窗口 |
| `MAX_WINDOW` | 1024 | 窗口硬上限 |
| `MAX_TOKENS_CAP` | 4096 | 单次生成上限硬顶 |
| `MAX_SESSIONS` | 128 | 并发会话上限 |
| `PROMPT_CACHE_CAP` | 64 | **单个提示词可缓存的词元数上限（可配置）**；超出后淘汰最旧词元，落后者补算 |

## 设计说明与已知限制

- **单进程**：uvicorn 单 worker，会话与缓存状态全在内存；水平扩展需要把状态外置（如 Redis）。
- **进程重启即丢失会话**：客户端重连时重新 POST 同 `request_id` 会按 201 重建（同参数下行为安全）。
- 已确认的词元仍保留在各会话缓冲中以便审计与重发；生产上可截断 `acked_seq` 之前的会话缓冲以省内存。
- 会话无 TTL，长期不确认会占槽位；生产上应加空闲回收。
- 补算采用从确定性流头重放的方式，开销为 O(位置)；教学模型下足够。若接真实模型，可在缓存中
  周期性保留 RNG/KV 快照以降低补算成本，协议层无需改动。
- 内置模型是确定性的教学实现（bigram 马尔可夫链），可整体替换为真实模型，只需让
  `TokenStream.next_token()` 逐词元产出即可，缓存与会话协议层无需改动。
- 不同提示词使用彼此独立的缓存，互不共享、互不影响。
