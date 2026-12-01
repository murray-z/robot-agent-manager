# 机器人云端大脑（robot-agent-manager）

单机器人 / 单用户的云端大脑 MVP：WSS 接入、子 Agent 路由、对话流式回复、任务编排与状态机、长短期记忆、工具调用、按 `robot_type` 配置本体能力、最小调试页与模拟客户端。

需求文档见 [doc/需求文档.md](doc/需求文档.md)。

## 1. 快速开始

### 本地运行

```bash
python3 -m pip install fastapi "uvicorn[standard]" pydantic PyYAML httpx websockets aiosqlite openai watchdog numpy
cp .env.example .env          # 按需填写 DASHSCOPE_API_KEY
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- 调试页：<http://127.0.0.1:8000/>（填写 `ADMIN_TOKEN`）
- 机器人模拟端：<http://127.0.0.1:8000/simulator>（浏览器内连接、对话、任务与资源上报）
- OpenAPI：<http://127.0.0.1:8000/docs>
- 健康检查：`GET /health`

### Docker

```bash
cp .env.example .env
docker compose up -d --build
```

### 模拟机器人

```bash
# 一轮多步任务
python3 -m sim_client.robot_sim --robot-type wheeled_v1 \
    --script "前进10米，左转90度，后退5米"

# 交互式
python3 -m sim_client.robot_sim --interactive
```

常用开关：`--drop-first-task`（丢弃首个 task 帧，验证重发）、`--no-control-ack`（不回控制回执）、`--disconnect-before-step 2`（两步之间断线，验证断连对账）、`--speed 2`。

### 测试

```bash
python3 -m pytest -q
```

测试使用 Fake LLM 与 Fake 工具，不访问外网。

## 2. 配置

### 环境变量（.env）

| 变量 | 说明 |
| --- | --- |
| `ROBOT_TOKEN` | 端侧固定设备密钥 |
| `ADMIN_TOKEN` | REST / observer WS / 调试页 token |
| `LLM_PROVIDER` | `dashscope` 或 `fake` |
| `LLM_MODEL` | 默认 `qwen-plus` |
| `DASHSCOPE_API_KEY` | 通义千问与 `text-embedding-v3` 密钥 |
| `TOOLS_MODE` | `free` 使用免费公开 API；`fake` 使用离线桩 |
| `TASK_NOTICE_MODE` | `llm` 由模型生成任务完成播报；`template` 使用固定文案 |
| `VECTOR_BACKEND` | `auto` / `chroma` / `sqlite` |
| `DATA_DIR` | SQLite 与向量库目录 |

完整列表见 [.env.example](.env.example)。

### 能力配置 `config/profiles/{robot_type}.yaml`

- **文件名即 `robot_type`**；端侧每次 `hello` 上报类型，云端自动选择；未注册回退 `default.yaml` 并在 `hello_ack` 标记 `profile_source=fallback`。
- `agents`：按业务域拆分的子 Agent。`type` 必须已注册（`chat` / `status` / `task` / `tool` / `memory` / `taskctl`）。
- `tools`：全局注册工具，Agent 通过 `tools` 引用；未授权不可调用。
- `capabilities`：由 `task` 类型 Agent 声明 `domain/intent/slots/超时/风险`；同一 `domain.intent` 只能属于一个启用 Agent。
- `safety.emergency_stop_intent`：无活动任务时“停下”下发的单步意图，必须存在。
- 启动时校验，非法直接失败；运行中热加载非法则拒绝并保留上一版本，支持版本回滚（最近 5 版）。

新增 Agent：编写模块并用 `@register_agent("your_type")` 注册，再在 profile 增加配置块即可，无需改路由与核心代码。

## 3. 端侧接入指南

端侧只需实现一个 WSS 客户端：建连握手 → 心跳/状态上报 → 接收任务并执行 → 回执与进度上报。参考实现见 [sim_client/robot_sim.py](sim_client/robot_sim.py)（可直接作为 SDK 骨架）。

### 3.1 建连与握手

WSS 地址：`/ws/robot`（本地 `ws://127.0.0.1:8000/ws/robot`）。

1. 建连后 **10 秒内**必须发送首帧 `hello`，否则连接被关闭（close code 4003）。
2. 云端校验通过后回 `hello_ack`，随后下发一条 `state_sync`（含当前活动任务与会话信息）。
3. `token` 为设备密钥（对应云端 `ROBOT_TOKEN`）；`robot_type` 需满足 `^[a-z0-9_]{1,32}$`，云端据此匹配 `config/profiles/{robot_type}.yaml`，未注册类型自动回退 `default.yaml`（`hello_ack.profile_source=fallback`）。

```json
{
  "version": "1.0", "kind": "system", "type": "hello",
  "msg_id": "0d1a...", "ts": 1700000000000,
  "data": {
    "robot_id": "bot-001",
    "robot_type": "wheeled_v1",
    "user_id": "u-001",
    "token": "robot-dev-token",
    "client_version": "fw-1.2.0"
  }
}
```

`hello_ack.data`：`session_id`（当前会话）、`server_version`、`robot_type`、`profile_version`、`profile_source`（`exact` / `fallback`）。

注意事项：

- 同一 `robot_id` 建立新连接时，旧连接收到 `error(CONN_REPLACED)` 并被关闭（close code 4001）。
- `user_id` 与已注册机器人绑定的用户不一致时拒绝连接（`AUTH_FAILED`）。
- 连接期间本体类型变更：重发一条 `hello` 即可热切换 profile，在途任务不受影响（`profile_version` 快照保留）。

### 3.2 统一信封

```json
{"version":"1.0","kind":"chat","type":"chat","msg_id":"...","turn_id":"...","plan_id":"...","unit_seq":1,"request_id":"...","ts":1700000000000,"data":{}}
```

| 字段 | 说明 |
| --- | --- |
| `version` | 协议版本，当前固定 `1.0`，不匹配返回 `VERSION_UNSUPPORTED` |
| `kind` | `chat` / `task` / `control` / `state` / `system`，约束 `type` 的合法取值 |
| `type` | 消息类型，见 3.3 / 3.4 |
| `msg_id` | 消息唯一 ID（端侧自行生成，如 UUID）。**云端按 `msg_id` 做 5 分钟幂等去重**：重发同一帧请复用同一 `msg_id`，云端会直接忽略 |
| `turn_id` | 一轮用户输入的 ID，由云端下发、端侧回执时无需填写 |
| `plan_id` / `unit_seq` | 一次输入拆多单元时的计划 ID 与单元序号，端侧透传记录即可 |
| `request_id` | 端侧注入 query 时自带的请求 ID，云端原样回传在 `chat_end` |
| `ts` | 毫秒时间戳 |

### 3.3 上行消息（端侧 → 云端）

| type | kind | data 字段 | 说明 |
| --- | --- | --- | --- |
| `hello` | system | `robot_id`*、`robot_type`、`user_id`*、`token`、`client_version` | 建连首帧 / 类型热切换 |
| `heartbeat` | system | `ts` | **建议 15s 一次**；超过 45s 无心跳（含其他上行）判离线，连接关闭（4002），在途任务标记 `interrupted` |
| `chat` | chat | `query`*、`session_id`、`request_id` | 语音/文本输入。`session_id` 填 `hello_ack` 返回值；不一致返回 `SESSION_MISMATCH` |
| `task_ack` | task | `task_id`*、`result`(`ok`/`duplicate`/`failed`)、`error` | 收到 `task` 帧后 **1s 内**回执；云端等不到会重发，最多 3 次后任务置 `failed` |
| `task_status` | task | `task_id`*、`step_id`*、`report_seq`、`status`、`progress`、`info`、`error_code` | 步骤状态/进度上报，见 3.5。`report_seq` 单调递增，过期上报被忽略 |
| `task_control_ack` | control | `task_id`*、`action`(`pause`/`resume`/`cancel`)、`result`(`ok`/`failed`)、`error` | 收到 `task_control` 的回执，0.5s 超时 × 3 次 |
| `robot_state` | state | `pose`、`battery`、`state`(`idle`/`executing`/`paused`/`error`) | 高频位姿与电量快照，建议 5s 一次 |
| `robot_health` | state | `reported_at`、`battery{percent,charging,voltage}`、`health`、`components[]`、`resources`、`errors[]` | 低频健康上报（默认 300s 或事件触发）。电量低于 20% / 组件 error 等**首次出现时云端会主动向用户播报** |
| `sync_request` | system | `last_msg_id` | 重连后主动请求 `state_sync` 对账 |

\* 必填。字段不合法会收到 `error(PROTOCOL_INVALID)`，`ref_msg_id` 指向非法帧。

### 3.4 下行消息（云端 → 端侧）

| type | kind | data 字段 | 端侧处理 |
| --- | --- | --- | --- |
| `hello_ack` | system | `session_id`、`server_version`、`robot_type`、`profile_version`、`profile_source` | 记录 `session_id` |
| `heartbeat_ack` | system | `ts` | 可忽略 |
| `chat_delta` | chat | `message_id`、`seq`、`delta` | 流式回复增量，按 `message_id`+`seq` 排序拼接 |
| `chat_end` | chat | `message_id`、`content`（全文）、`sources`、`interrupted`、`request_id` | 一轮回复结束；`content` 为权威全文，可直接替换拼接结果 |
| `task` | task | `task_id`、`mode`(`serial`/`parallel`)、`steps[]` | 任务下发，见 3.5 |
| `task_control` | control | `task_id`、`action`(`pause`/`resume`/`cancel`)、`nlg`、`reason` | 控制在途任务；`nlg` 为建议播报文案（可选），执行后必须回 `task_control_ack` |
| `state_sync` | state | `active_task`、`session_id`、`last_msg_id` | 重连/建连后的状态对账：`active_task` 为需要继续执行或确认的任务快照 |
| `error` | system | `code`、`message`、`ref_msg_id` | 错误回执，见 3.6 |

### 3.5 任务生命周期（端侧核心流程）

`task` 帧 data 示例：

```json
{
  "task_id": "task_abc123",
  "mode": "serial",
  "steps": [
    {"step_id": "task_abc123_s1", "seq": 1, "domain": "control", "intent": "forward",
     "slots": {"distance": "10米"}, "timeout_ms": 60000},
    {"step_id": "task_abc123_s2", "seq": 2, "domain": "control", "intent": "turn_left",
     "slots": {"angle": "90度"}, "timeout_ms": 30000}
  ]
}
```

端侧执行流程：

1. 收到 `task` → 1s 内回 `task_ack`（`ok`；重复收到同一 `task_id` 回 `duplicate`；无法执行回 `failed` + `error`）。
2. 按 `mode` 执行（`serial` 顺序执行，`parallel` 仅音乐等可并行域）。每步开始时上报 `task_status(status=running)`，进行中定期上报 `progress`（0-100）。
3. 每步结束上报终态：`success` / `failed`（带 `error_code`、`info`）/ `timeout`。
4. 全部步骤 `success` 后任务结束；步骤 `failed`/`timeout` 时云端即判任务失败（后续步骤无需继续执行，云端自动置 `skipped`）。

关键规则：

- **急停/取消走确定性路由**，不经模型判断：有活动任务走 `task_control(cancel)`；无活动任务时云端会下发一个单步停止任务（profile 的 `emergency_stop_intent`），端侧按普通任务回执执行即可。

- **`step_id` 必须原样回传**，不要自行构造。
- **`report_seq` 逐步递增**（同一 step 内单调递增即可），迟到/乱序的旧状态会被云端丢弃。
- **暂停/继续/取消**：收到 `task_control(pause/resume/cancel)` 后回 `task_control_ack`；`cancel` 后任务终态为 `cancelled`，步骤上报 `cancelled` 终态。
- **步骤超时兜底**：`timeout_ms` 之后云端还会给 30s 宽限（默认 `STEP_FALLBACK_GRACE`），仍无终态则云端主动下发 `task_control(cancel, reason=step_overdue)`。
- **串行多步任务**：每完成一个非末步，云端会向用户播报进度；末步完成由任务终态播报。端侧只需如实上报，无需额外处理。
- **断线重连**：执行中断线的步骤被标记 `interrupted`，重连后云端下发 `state_sync`；两步之间中断的任务自动恢复 `running`，执行中中断的任务会由云端询问用户是否重试，端侧等待新 `task` 即可。

云端侧的任务状态机（供对账参考）：`created → dispatched → running → success / failed / cancelled / timeout`，分支 `paused`（暂停）、`interrupted`（断线）。暂停超 10 分钟自动取消；中断超 10 分钟判 `failed`。

### 3.6 错误码与关闭码

`error.data.code` 取值：

| code | 场景 |
| --- | --- |
| `AUTH_FAILED` | 设备密钥错误 / user_id 与已绑定机器人不一致 |
| `PROTOCOL_INVALID` | 信封或 data 字段不合法 / 未支持的上行 type / 首帧不是 hello |
| `VERSION_UNSUPPORTED` | 协议版本不匹配 |
| `CONN_REPLACED` | 同 robot_id 新连接建立，旧连接被替换 |
| `SESSION_MISMATCH` | chat 上行携带的 session_id 与当前会话不一致 |
| `PROFILE_LOAD_FAILED` | 云端配置加载失败 |
| `TASK_CONFLICT` | 上一任务取消未确认时又下发新任务 |
| `TASK_ACK_TIMEOUT` | 任务重发 3 次仍未收到 task_ack |
| `ROBOT_OFFLINE` | 下发时连接已断开 |
| `INTERNAL_ERROR` | 云端内部错误 |

WS 关闭码：`4001` 连接被替换 / `4002` 心跳超时 / `4003` 握手超时或鉴权、协议错误。收到 4001/4002 后按指数退避重连，重连成功后发 `sync_request` 对账。

### 3.7 端侧联调清单

- [ ] hello 握手成功，收到 `hello_ack` 且 `profile_source=exact`（若为 `fallback`，说明云端缺 `{robot_type}.yaml`，找云端同学补配置）
- [ ] 心跳 15s 一次，断网 45s 后任务正确标记 `interrupted`
- [ ] 收 `task` 回 `task_ack`，重复帧回 `duplicate`
- [ ] 步骤 `running/progress/success` 全链路上报，`step_id` 原样回传
- [ ] `task_control(pause/resume/cancel)` 均能正确回执与执行
- [ ] 步骤失败/超时后停止执行后续步骤
- [ ] 重连后 `sync_request` → `state_sync` 对账，恢复未执行步骤
- [ ] `robot_state` 5s 上报、`robot_health` 低频上报（含电压）
- [ ] 同一帧重发复用同一 `msg_id`（验证云端幂等去重）

## 4. 调试与管理接口

均需 `X-Admin-Token`（或 `?token=`）：

- `GET /status`、`GET /tasks`、`GET /tasks/{id}`
- `GET /memories`、`DELETE /memories/{id}`、`DELETE /memories?session_id=...`、`DELETE /memories`
- `GET /admin/profiles`、`POST /admin/profiles/{robot_type}/reload`、`POST /admin/profiles/{robot_type}/rollback`
- `GET /admin/agents`、`GET /admin/robots/{robot_id}`
- `POST /debug/chat`（注入一条用户 query，流式结果从 observer WS 获取）

列表接口支持 `limit/offset`（默认 20，最大 100）。

## 5. 部署与 TLS

本地开发默认允许 `ws://`。生产建议：

```bash
bash deploy/generate_cert.sh
# 方式一：uvicorn 直连 TLS
uvicorn app.main:app --host 0.0.0.0 --port 8443 \
  --ssl-keyfile deploy/certs/key.pem --ssl-certfile deploy/certs/cert.pem
# 方式二：Nginx 终止 TLS（配置见 deploy/nginx.conf）
```

同时将 `ALLOW_INSECURE_WS=false`，并更换默认 `ROBOT_TOKEN` / `ADMIN_TOKEN`。

## 6. 数据

- SQLite：`data/app.db`（sessions、messages、tasks、task_steps、memories、agent_runs 等）
- 向量：`data/chroma`（安装 `chromadb` 后自动启用：`pip install chromadb` 或 `pip install .[chroma]`；未安装时回退 SQLite 向量表）
- 记忆：每累计 N 轮（默认 10）跨会话总结；召回 Top-5；相似度 ≥0.9 时由 LLM 判定覆盖/合并/保留

## 7. 已知边界（MVP）

- 单机器人、单用户；无账号体系与计费。
- 天气、新闻、股票等检索统一为一个 `web_search` 工具，走火山引擎联网搜索（`DOUBAO_API_KEY`）；未配置或调用失败时自动回退 Google News RSS；均可替换 `ToolProvider`。
- “停下/暂停/继续”在仅有单个活动任务的模型下按确定性规则处理；无活动任务时追问澄清。
- 断连时正在执行的运动步标记 `interrupted`，不自动重跑；重连后由端侧按 `state_sync` 继续未执行步骤，执行中断的步骤需用户确认。
