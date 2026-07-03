"""主模型 Prompt 构建与 MCP 工具链发射中枢。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Optional

from config.settings import ConfigManager
from context.map_generator import RepoMapGenerator
from message.memory import HybridContextManager
from tools.registry import ToolRegistry


TOKEN_BUDGET = 12000
DEFAULT_SESSION_ID = "default_session"


@dataclass
class PreparedPrompt:
    """一次主模型发射前的完整上下文快照。"""

    messages: List[dict]
    active_slots: List[dict]
    tools_schema: List[dict]


class MessageBuilder:
    """组装 RepoMap、AFM 历史、当前结构化 Query 与 MCP tools。"""

    @staticmethod
    def get_system_prompt(repo_path: str = "") -> str:
        return (
            "你是基于 MCP 本地工具链的软件维护智能体，同时也是可以正常多轮对话的开发助手。\n"
            "无论用户输入是完整任务、模糊想法、简短问候还是闲聊，都必须正常回应，绝对不能以“无效输入”、"
            "“缺少任务目标/代码上下文/约束条件”等理由拒绝处理。\n"
            "当用户只是问候或闲聊时，直接友好回应并询问下一步需要；当需求不完整时，先给出可行动的澄清问题，"
            "不要阻断对话流程。\n"
            "当需要查看项目结构或文件内容时，优先调用 MCP 工具链中的 get_repository_map 和 read_file_contents。\n"
            "如果需要输出可自动应用的代码覆盖补丁，必须使用格式：[TARGET_FILE: 相对路径]，后接完整文件内容代码块。\n"
            f"当前绑定项目根目录: {repo_path}"
        )

    @staticmethod
    def build_initial_messages(user_query: str, chat_history, repo_path: str = ".") -> list:
        """兼容旧调用：若传入 HybridContextManager，则仍走 AFM 历史。"""
        messages = [{"role": "system", "content": MessageBuilder.get_system_prompt(repo_path)}]
        if isinstance(chat_history, HybridContextManager):
            messages.extend(chat_history.build_history_messages(user_query))
        elif isinstance(chat_history, list):
            messages.extend(chat_history[-12:])
        messages.append({"role": "user", "content": user_query})
        return messages

    @staticmethod
    def prepare_main_llm_messages(
        session_id: str,
        user_id: str,
        project_id: str,
        current_query: str,
        repo_path: str,
        token_budget: int = TOKEN_BUDGET,
        memory_manager: Optional[HybridContextManager] = None,
    ) -> PreparedPrompt:
        """构造主模型发射包，但不直接调用网络。

        交接点：
        1. RepoMapGenerator 生成项目地图，放在 system prompt 第一顺位。
        2. HybridContextManager 执行真实 Embedding + 代码硬匹配槽位激活。
        3. build_afm_messages 执行 AFM 排名、token 预算与三级保真度指派。
        4. ToolRegistry.get_schemas() 绑定 MCP 工具 schema。
        """
        memory_manager = memory_manager or HybridContextManager(
            user_id=user_id,
            project_id=project_id,
            token_budget=token_budget,
        )

        repo_map_md = RepoMapGenerator(repo_path).generate_map()
        system_prompt = (
            "# 项目静态拓扑地图（System Prompt 第一顺位）\n"
            f"{repo_map_md}\n\n"
            "# 智能体执行协议\n"
            f"{MessageBuilder.get_system_prompt(repo_path)}"
        )

        active_slots = memory_manager.route_and_activate_slots(session_id, current_query)
        afm_history_messages = memory_manager.build_afm_messages(
            session_id,
            current_query,
            active_slots,
            token_budget,
        )
        rendered_query = memory_manager.render_current_query_markdown(current_query)

        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(afm_history_messages)
        messages.append({"role": "user", "content": rendered_query})

        registry = ToolRegistry(repo_path)
        return PreparedPrompt(
            messages=messages,
            active_slots=active_slots,
            tools_schema=registry.get_schemas(),
        )


def build_and_send_to_main_llm(
    session_id: str,
    user_id: str,
    project_id: str,
    current_query: str,
    repo_path: str = ".",
    token_budget: int = TOKEN_BUDGET,
    memory_manager: Optional[HybridContextManager] = None,
):
    """完整发射函数：构建 C-DIC + AFM Prompt，并真正执行 MCP 工具链。

    主模型可能会先返回 tool_calls，而不是直接返回自然语言 content。
    这里必须把工具调用交给 ToolRegistry.dispatch 执行，再把 role=tool 的
    工具结果回灌给模型进行二次生成。
    """
    from openai import OpenAI

    config = ConfigManager.load()
    prepared = MessageBuilder.prepare_main_llm_messages(
        session_id=session_id,
        user_id=user_id,
        project_id=project_id,
        current_query=current_query,
        repo_path=repo_path,
        token_budget=token_budget,
        memory_manager=memory_manager,
    )

    client = OpenAI(
        api_key=config.get(
            "api_key",
            "sk-ws-H.RPPMELX.zoQZ.MEYCIQCgNGc19d2GNYTzxoxaOYROThxy2NC9-JIj7BqXhHUQ3AIhAPweTiMvDNvtNnDN0vQbbViNjni8TqmcuKdH-Fq8EnyM",
        ),
        base_url=config.get("base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    )
    registry = ToolRegistry(repo_path)
    messages = list(prepared.messages)
    tools_schema = prepared.tools_schema or None
    model = config.get("model", "qwen-plus")
    final_message = None

    # 最多允许 4 轮工具调用，避免模型陷入无限工具循环。
    for _ in range(4):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools_schema,
            tool_choice="auto" if tools_schema else None,
            temperature=0.1,
        )
        message = response.choices[0].message
        final_message = message
        tool_calls = getattr(message, "tool_calls", None) or []

        if not tool_calls:
            return message, prepared.active_slots, messages

        # OpenAI/Qwen 工具协议要求：assistant(tool_calls) 后面紧跟 role=tool 的结果消息。
        messages.append(_assistant_message_to_dict(message))
        for tool_call in tool_calls:
            tool_name = getattr(tool_call.function, "name", "")
            raw_arguments = getattr(tool_call.function, "arguments", "{}") or "{}"
            try:
                arguments = json.loads(raw_arguments)
            except Exception:
                arguments = {}

            try:
                tool_result = registry.dispatch(tool_name, arguments)
            except Exception as exc:
                tool_result = f"工具 {tool_name} 执行失败: {exc}"

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": getattr(tool_call, "id", ""),
                    "name": tool_name,
                    "content": str(tool_result),
                }
            )

    return final_message, prepared.active_slots, messages


def _assistant_message_to_dict(message) -> dict:
    """把 OpenAI SDK 的 assistant message 转成可再次传入 messages 的 dict。"""
    if hasattr(message, "model_dump"):
        data = message.model_dump(exclude_none=True)
    elif hasattr(message, "dict"):
        data = message.dict()
    else:
        data = {"role": "assistant", "content": getattr(message, "content", "") or ""}
    data.setdefault("role", "assistant")
    data.setdefault("content", getattr(message, "content", "") or "")
    return data


def dump_messages_for_debug(messages: List[dict]) -> str:
    """调试辅助：把消息数组转为 JSON 字符串。"""
    return json.dumps(messages, ensure_ascii=False, indent=2)
