# core/orchestrator.py
"""
RepoEngineer - MCP 智能体自治核心。

本模块是主模型发射与本地工具调用循环的控制层：
1. 进入模型前调用 MessageBuilder，强制走 RepoMap + C-DIC 槽位路由 + AFM 动态退化。
2. 模型请求工具时，只把工具执行摘要推给 UI，避免跨线程传输巨型源码导致闪退。
3. 最终答案返回后由 UI 调用 HybridContextManager.write_back_dual_track 做双轨写回。
"""

from __future__ import annotations

import html
import json
import traceback
from typing import Any, Optional

from PyQt6.QtCore import QThread, pyqtSignal

from llm.client import LLMClient
from message.builder import DEFAULT_SESSION_ID, MessageBuilder
from message.memory import HybridContextManager
from tools.registry import ToolRegistry


class AIWorker(QThread):
    """后台线程：负责主模型请求、MCP 工具循环与异常隔离。"""

    chunk_received = pyqtSignal(str)
    finished_output = pyqtSignal(str)

    def __init__(
        self,
        user_query: str,
        repo_path: str,
        memory_manager: Optional[HybridContextManager] = None,
        session_id: str = DEFAULT_SESSION_ID,
        user_id: str = "default_user",
        project_id: str = "default_project",
        token_budget: int = 12000,
    ):
        super().__init__()
        self.user_query = str(user_query or "").strip()
        self.repo_path = str(repo_path or "").strip()
        self.memory_manager = memory_manager
        self.session_id = session_id
        self.user_id = user_id
        self.project_id = project_id
        self.token_budget = token_budget
        self.client: Optional[LLMClient] = None
        self.active_slots: list[dict] = []

    @staticmethod
    def _make_tool_call_dict(tool_call: Any, turn: int, index: int) -> dict:
        """把 SDK 的 tool_call 对象拆成纯 dict，避免 PyQt 跨线程处理复杂对象时崩溃。"""
        call_id = getattr(tool_call, "id", None) or f"call_turn_{turn}_{index}"
        function = getattr(tool_call, "function", None)
        name = getattr(function, "name", "") if function else ""
        arguments = getattr(function, "arguments", "{}") if function else "{}"
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        return {
            "id": str(call_id),
            "type": "function",
            "function": {"name": str(name or ""), "arguments": arguments or "{}"},
        }

    @staticmethod
    def _compact_tool_result(text: str, limit: int = 24000) -> str:
        """工具结果进入模型上下文前做体积保护，保留首尾关键代码线索。"""
        text = str(text or "")
        if len(text) <= limit:
            return text
        half = limit // 2
        return (
            text[:half]
            + "\n\n...[系统已压缩过长工具结果，中间内容省略；代码记忆会优先保留首尾关键片段]...\n\n"
            + text[-half:]
        )

    def stop(self) -> None:
        if self.client is not None:
            self.client.cancel()

    def run(self) -> None:
        """启动 MCP 自治循环。所有异常都变成 Markdown 返回 UI，防止闪退。"""
        try:
            self.client = LLMClient()
            registry = ToolRegistry(self.repo_path)

            prepared = MessageBuilder.prepare_main_llm_messages(
                session_id=self.session_id,
                user_id=self.user_id,
                project_id=self.project_id,
                current_query=self.user_query,
                repo_path=self.repo_path,
                token_budget=self.token_budget,
                memory_manager=self.memory_manager,
            )
            self.active_slots = prepared.active_slots
            messages = prepared.messages
            tools_schema = prepared.tools_schema

            max_turns = 10
            full_response_accumulated = ""

            for turn in range(1, max_turns + 1):
                if self.client.is_interrupted:
                    break

                ai_message = self.client.send_mcp_request(messages, tools_schema)
                if not ai_message:
                    break

                ai_content = getattr(ai_message, "content", "") or ""
                tool_calls = getattr(ai_message, "tool_calls", None) or []

                if tool_calls:
                    tool_call_dicts = [
                        self._make_tool_call_dict(tool_call, turn, index)
                        for index, tool_call in enumerate(tool_calls)
                    ]
                    assistant_msg = {"role": "assistant", "tool_calls": tool_call_dicts}
                    if ai_content:
                        assistant_msg["content"] = str(ai_content)
                    messages.append(assistant_msg)

                    for index, tool_call in enumerate(tool_calls):
                        normalized = tool_call_dicts[index]
                        tool_name = normalized["function"]["name"]
                        raw_args = normalized["function"]["arguments"]
                        call_id = normalized["id"]

                        try:
                            tool_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        except Exception:
                            tool_args = {}

                        safe_args = html.escape(str(tool_args))
                        self.chunk_received.emit(
                            f"\n\n> ⚙️ **[AI 智能体行动]** 正在调用本地 MCP 工具: `{tool_name}`\n"
                            f"> `目标参数`: {safe_args}\n\n"
                        )

                        try:
                            execution_result = registry.dispatch(tool_name, tool_args)
                        except Exception as exc:
                            execution_result = f"【本地工具执行异常】: {exc}"

                        compacted_result = self._compact_tool_result(str(execution_result))
                        self.chunk_received.emit(
                            f"\n> 📥 **[系统响应]** 工具 `{tool_name}` 返回 {len(str(execution_result))} 字节，"
                            "已送回主模型内核。\n\n"
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call_id,
                                "name": tool_name,
                                "content": compacted_result,
                            }
                        )
                    continue

                full_response_accumulated = str(ai_content)
                messages.append({"role": "assistant", "content": full_response_accumulated})
                self.chunk_received.emit(full_response_accumulated)
                break

            else:
                self.chunk_received.emit("\n\n⚠️ **[系统提示]**: 工具循环达到安全上限，已自动停止。")

            self.finished_output.emit(str(full_response_accumulated))

        except Exception as exc:
            error_msg = f"\n\n❌ **系统异常**: {exc}\n\n```python\n{traceback.format_exc()}\n```"
            self.chunk_received.emit(error_msg)
            self.finished_output.emit("")
