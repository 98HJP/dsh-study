"""进程池版多用户 Agent 服务：FastAPI + DeepSeek Harness SDK。

相比 main.py（每请求现起现关进程）的优化：
  启动时建好 POOL_SIZE 个常驻 dsh 进程，请求复用，省掉每次几秒的启动开销。

能这么干的地基（2026-11-20 均已实测）：
  1. 会话状态全在磁盘（dsh-home/sessions），进程无状态 → 存档是本体，进程是苦力
  2. resume_session 恢复历史 + 最后设置的 cwd（working-directory/change 事件会重放）

一个关键约束（实测）：worker 加载过的会话，写句柄一直攥在它手里（SDK 没有释放接口），
别的进程再 resume 会报 "already owned"。所以同一会话必须永远路由到同一个 worker——
按 session_id 哈希分片，天然满足亲和性，连锁都只用每 worker 一把。
"""

import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from zlib import crc32

from deepseek_harness import DeepSeekHarness
from deepseek_harness.errors import HarnessError
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent.parent
DSH_HOME = BASE / "dsh-home"      # 共享档案室：全部会话存档，全局只此一个
WORKSPACES = BASE / "workspaces"  # 各用户工位的根目录
PROFILE = "sdk-minimal"
POOL_SIZE = 4  # 常驻 worker 数 = 预期并发对话数，和注册用户数无关

# 读 .env（项目根或 code/ 下都行），支持 MODEL_NAME / API_KEY / BASE_URL
load_dotenv(BASE / ".env")
load_dotenv(Path(__file__).parent / ".env")
MODEL = os.environ.get("MODEL_NAME", "deepseek-v4-flash")
API_KEY = os.environ.get("API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
# 注意：dsh 走 Anthropic /v1/messages 协议（实测），BASE_URL 填服务根地址、不带 /v1，
# 且对方必须支持 Anthropic Messages 格式——只支持 OpenAI /chat/completions 的中转站不能直接用
BASE_URL = os.environ.get("BASE_URL") or os.environ.get("DEEPSEEK_BASE_URL")


def make_harness() -> DeepSeekHarness:
    # cwd 只是兜底：每个请求都会 set_working_directory 扳到用户工位
    return DeepSeekHarness(
        cwd=str(WORKSPACES), dsh_home=str(DSH_HOME), profile=PROFILE,
        model=MODEL, api_key=API_KEY, base_url=BASE_URL,
    )


class Worker:
    def __init__(self):
        self.harness = make_harness()
        self.lock = threading.Lock()  # 同一 worker 的请求串行（SDK 客户端并发未验证）


workers: list[Worker] = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI 的生命周期钩子：服务启动和关闭时各执行一段。

    FastAPI 的约定：yield 之前的代码在"开始接客前"跑（启动准备），
    yield 之后的代码在"停止接客后"跑（收尾清理）。
    @asynccontextmanager 把这个生成器函数包成异步上下文管理器，
    FastAPI 内部就能用 async with 的方式进入/退出它。
    """
    # 启动准备①：密钥检查。API_KEY 或 DEEPSEEK_API_KEY 有一个就行（.env 也行），
    # 没有就当场报错退出——别等用户发了请求才发现调不了模型
    if not API_KEY:
        raise RuntimeError("请在 .env 或环境变量里设置 API_KEY（或 DEEPSEEK_API_KEY）再启动服务")

    # 启动准备②：各用户工位的根目录，不存在就建（exist_ok=True：已存在不报错）
    WORKSPACES.mkdir(parents=True, exist_ok=True)

    # 启动准备③：创建进程池——循环 POOL_SIZE 次，每次造一个常驻 worker
    for _ in range(POOL_SIZE):
        w = Worker()        # 只是构造 Python 客户端对象 + 一把锁，进程还没起（懒启动）
        w.harness.start()   # 这里才真正 spawn 一个 dsh 进程。
                            # 第 1 个 worker 启动时顺带完成 dsh_home 自动初始化；
                            # 顺序创建（不是并发），所以没有两个进程同时初始化打架的问题
        workers.append(w)   # 放进全局列表。池子建好，请求来了按哈希挑着用

    # yield：把控制权交给 FastAPI，服务开始接收请求。
    # 服务运行期间代码就"停"在这一行；收到关闭信号（Ctrl+C）才继续往下走
    yield

    # 收尾清理：逐个关闭 worker 的 dsh 进程。
    # 不关的话进程会变孤儿一直挂着；写句柄随进程退出释放，
    # 之后别的进程（比如下次启动的新池子）才能 resume 这些会话
    for w in workers:
        w.harness.close()


app = FastAPI(lifespan=lifespan)


class ChatRequest(BaseModel):
    # 这两个值要拼进路径和 session_id，白名单挡住 ../ 之类的注入
    user_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    conversation_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    message: str = Field(min_length=1)


# 同步 def：FastAPI 放进线程池跑，多个请求才能同时打到不同 worker
@app.post("/chat")
def chat(req: ChatRequest):
    workspace = WORKSPACES / req.user_id
    workspace.mkdir(parents=True, exist_ok=True)
    session_id = f"{req.user_id}:{req.conversation_id}"

    # 哈希分片：同一会话永远落到同一 worker（写句柄亲和）；
    # 同 worker 的锁顺带保证了同会话串行（单写者锁），不同会话打到不同 worker 并行
    w = workers[crc32(session_id.encode()) % POOL_SIZE]
    with w.lock:
        try:
            try:
                session = w.harness.resume_session(session_id)  # 磁盘有存档：读档
            except HarnessError:
                # 两种情况走这：全新会话（开档）；或本 worker 已加载过（resume 报
                # "already open"，start_session 只是拿内存句柄，不会重建）
                session = w.harness.start_session(session_id)
            # 统一扳到用户工位：新会话必须设；老会话 resume 已恢复，再设一次是幂等保险
            session.set_working_directory(str(workspace))
            result = session.run(req.message)
        except HarnessError as e:
            w.harness.close()          # 进程可能坏了：换个新的，它名下的会话
            w.harness = make_harness()  # 下次请求从磁盘 resume 即可，不丢记忆
            raise HTTPException(status_code=502, detail=str(e))

    # 模型调用失败不抛异常，而是正常结束但 finish_reason="error"、回复为空
    if result.finish_reason == "error":
        raise HTTPException(status_code=502, detail="模型调用失败，详见 dsh-home/sessions 下的会话日志")

    return {"session_id": session_id, "reply": result.final_response}


# ---------- 给前端界面用的只读接口：页面 + 会话列表 + 历史回显 ----------
# 不另存一份对话记录：直接解析 dsh 会话日志（单一事实源）。
# 用户消息在 user/message 事件（source.kind=="user"，排除 runtime-context 系统注入），
# AI 回复在 assistant/message 事件，标题在 session/title 事件。

SESSIONS = DSH_HOME / "sessions"
ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


def _parse_log(path: Path):
    """从会话日志提取标题和 用户/AI 交替的消息列表"""
    title, messages = "", []
    for line in path.open(encoding="utf-8"):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = e.get("type")
        if t == "session/title":
            title = e.get("data", {}).get("title", "")
        elif t == "user/message" and e.get("data", {}).get("source", {}).get("kind") == "user":
            text = "".join(b.get("text", "") for b in e["data"].get("content", []) if b.get("type") == "text")
            if text:
                messages.append({"role": "user", "text": text})
        elif t == "assistant/message":
            data = e.get("data", {})
            msg = data.get("message", data)  # 两种落盘格式都兼容（同 SDK final_response 的读法）
            text = "".join(b.get("text", "") for b in msg.get("content", []) if isinstance(b, dict) and b.get("type") == "text")
            if text:
                messages.append({"role": "assistant", "text": text})
    return title, messages


@app.get("/conversations")
def conversations(user_id: str = Query(pattern=ID_PATTERN)):
    # 会话目录名 = session_id 转义（白名单字符里只有 : 会变成 ~003A）
    result = []
    for log in SESSIONS.glob(f"*/{user_id}~003A*/session.v*.jsonl"):
        conv = log.parent.name.split("~003A", 1)[1]
        title, _ = _parse_log(log)
        result.append({"conversation_id": conv, "title": title or conv, "updated_at": log.stat().st_mtime})
    result.sort(key=lambda x: x["updated_at"], reverse=True)  # 最近聊的排最前
    return result


@app.get("/history")
def history(user_id: str = Query(pattern=ID_PATTERN), conversation_id: str = Query(pattern=ID_PATTERN)):
    logs = sorted(SESSIONS.glob(f"*/{user_id}~003A{conversation_id}/session.v*.jsonl"))
    if not logs:
        return {"title": "", "messages": []}
    title, messages = _parse_log(logs[-1])
    return {"title": title, "messages": messages}
