# tools/registry.py
from tools.file_ops import mcp_get_repo_map, mcp_read_file


class ToolRegistry:
    def __init__(self, repo_path: str):
        self.repo_path = repo_path

        # 1. 组装给大模型 API 契约看的 Tools 声明数组 (OpenAI / DeepSeek 标准格式)
        self.tools_schema = [
            {
                "type": "function",
                "function": {
                    "name": "get_repository_map",
                    "description": "获取整个项目的静态结构地图（包含所有文件路径、类、函数骨架及签名）。当需要寻找某个类在哪个文件、或者了解项目全局架构时调用。",
                    "parameters": {
                        "type": "object",
                        "properties": {},  # 静态地图不需要参数，直接扫描当前绑定的 repo_path
                        "required": []
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file_contents",
                    "description": "根据相对路径，精准读取项目中某一个文件的全部源码内容。在准备修改该文件、或者需要深入了解其内部逻辑时调用。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "relative_path": {
                                "type": "string",
                                "description": "文件在项目内部的相对路径，例如 'ui/main_window.py' 或 'main.py'"
                            }
                        },
                        "required": ["relative_path"]
                    }
                }
            }
        ]

    def get_schemas(self) -> list:
        """返回给 LLM 客户端投递的声明"""
        return self.tools_schema

    def dispatch(self, tool_name: str, arguments: dict) -> str:
        """
        高内聚路由中心：当大模型决定调用某个工具时，主程序把工具名和参数丢进这里，
        这里负责在本地执行完对应的 Python 函数，并把执行结果（纯字符串）吐出来返回给大模型。
        """
        if tool_name == "get_repository_map":
            return mcp_get_repo_map(self.repo_path)

        elif tool_name == "read_file_contents":
            rel_path = arguments.get("relative_path", "")
            return mcp_read_file(self.repo_path, rel_path)

        else:
            return f"【核心系统通知】: 找不到名为 {tool_name} 的本地 MCP 工具。"