# dsh-study

DeepSeek Harness（dsh）学习研究记录 + 可跑的多用户 Agent 服务示例。

dsh 是 DeepSeek 官方开源的 Agent Harness 框架（MIT），理念 **Model + Harness = Agent**：模型是大脑，harness 是手脚。本仓库走 Python SDK 路线，记录从安装、多用户服务化到上下文压缩机制的实测结论。

## 仓库结构

```
.
├── code/
│   ├── main.py             # 极简版：每请求独立 dsh 进程（对照用）
│   ├── main_pool.py        # 进程池版：常驻 worker + 哈希分片 + resume（推荐）
│   ├── requirements.txt
│   └── static/index.html   # 演示前端（登录 / 会话列表 / 聊天）
├── notes/
│   ├── 1. dsh-sdk.md       # 安装、DSH_HOME / cwd / profile 概念
│   └── 2. 多用户基础使用.md  # 多用户映射、resume 踩坑、进程池、自动压缩
├── .env.example
└── README.md
```

## 快速开始

```bash
pip install -r code/requirements.txt
cp .env.example .env        # 填入 API_KEY
cd code
uvicorn main_pool:app --host 127.0.0.1 --port 8001
```

打开 http://127.0.0.1:8001 ，输入用户名进入工作区即可聊天。

`.env` 三个变量：`MODEL_NAME` / `API_KEY` / `BASE_URL`。注意 dsh 走 **Anthropic `/v1/messages` 协议**，中转站必须支持该格式；只支持 OpenAI `/chat/completions` 的中转站不能直接用。

## 核心结论（实测）

- 会话状态全在磁盘（`dsh-home/sessions`，只追加 JSONL），进程无状态 → **存档是本体，进程是苦力**
- 跨进程续聊必须 `resume_session`；resume 会恢复历史 + 最后设置的 cwd
- worker 加载过的会话写句柄不释放 → 同一会话必须路由到同一 worker（`crc32(session_id) % N` 哈希分片）
- 上下文自动压缩默认开启：**压的是模型视野，不是磁盘档案**；先剪枝（若装）再摘要
- 模型调用失败不抛异常：`finish_reason="error"` + 空回复，需自行判断

## 安全提示（演示级，勿直接生产）

- `sdk-minimal` 为 full-access，cwd 只是约定不是围栏；真隔离需沙箱 / 容器 / OS 权限
- 无鉴权：`user_id` 客户端可任意填写；生产需加认证
- 切勿提交 `.env`、`dsh-home/`、`workspaces/`（已 .gitignore）

## 参考

- [Python SDK 官方文档](https://deepseek-harness.github.io/deepseek-harness/guide/python-sdk)
- [压缩子系统官方文档](https://deepseek-harness.github.io/deepseek-harness/reference/subsystems/compaction)
- [官方仓库 deepseek-ai/deepseek-harness](https://github.com/deepseek-ai/deepseek-harness)

## License

MIT
