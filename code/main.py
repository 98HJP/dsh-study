"""极简多用户 Agent 服务：FastAPI + DeepSeek Harness SDK。

多用户的实现就靠两条映射（每个请求只变这两样，其余全局共享）：
  user_id         -> cwd        = workspaces/{user_id}/   每人一个独立工作目录
  conversation_id -> session_id = {user_id}:{conv_id}     每段对话一份独立记忆
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from deepseek_harness import DeepSeekHarness
from deepseek_harness.errors import HarnessError
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# 目录布局：code/ 的上一级（项目根）下放档案室和各用户工作台
BASE = Path(__file__).resolve().parent.parent
DSH_HOME = BASE / "dsh-home"      # 共享档案室：配置 + 全部会话日志，全局只此一个
WORKSPACES = BASE / "workspaces"  # 各用户工作台的根目录

PROFILE = "sdk-minimal"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("请先设置环境变量 DEEPSEEK_API_KEY 再启动服务")
    WORKSPACES.mkdir(parents=True, exist_ok=True)
    # 启动时先跑一个空进程，触发 dsh_home 自动初始化，
    # 避免两个用户的首个请求同时初始化产生竞争
    with DeepSeekHarness(cwd=str(WORKSPACES), dsh_home=str(DSH_HOME), profile=PROFILE):
        pass
    yield


app = FastAPI(lifespan=lifespan)


class ChatRequest(BaseModel):
    # 只允许字母数字下划线连字符：这两个值要拼进路径和 session_id，必须挡住 ../ 之类的注入
    user_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    conversation_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    message: str = Field(min_length=1)


# 用同步 def：FastAPI 会把它放进线程池跑，多个请求互不阻塞事件循环
@app.post("/chat")
def chat(req: ChatRequest):
    workspace = WORKSPACES / req.user_id
    workspace.mkdir(parents=True, exist_ok=True)  # 新用户首次请求时自动建工作台
    session_id = f"{req.user_id}:{req.conversation_id}"

    # 极简做法：每个请求起一个独立 dsh 进程，用完即关。
    # 进程间天然隔离，不用考虑 SDK 客户端的线程安全；代价是每次请求有几秒启动开销。
    try:
        with DeepSeekHarness(cwd=str(workspace), dsh_home=str(DSH_HOME), profile=PROFILE) as harness:
            # 跨进程续聊必须先 resume 把磁盘上的历史恢复进内存；
            # 直接 run 同名 session 会报 "already exists"（run 只认内存里的会话）
            try:
                session = harness.resume_session(session_id)
            except HarnessError:
                session = harness.start_session(session_id)  # 新对话
            result = session.run(req.message)
    except HarnessError as e:
        # 传输/协议层错误（如进程起不来）归到这里
        raise HTTPException(status_code=502, detail=str(e))

    # 模型调用失败（如密钥无效）不会抛异常，而是正常结束但 finish_reason="error"、回复为空
    if result.finish_reason == "error":
        raise HTTPException(status_code=502, detail="模型调用失败，详见 dsh-home/sessions 下的会话日志")

    return {"session_id": session_id, "reply": result.final_response}
