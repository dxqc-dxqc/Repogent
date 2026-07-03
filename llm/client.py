# llm/client.py
import json
from openai import OpenAI
from config.settings import ConfigManager

class LLMClient:
    def __init__(self):
        self.refresh_config()
        self.is_interrupted = False

    def refresh_config(self):
        config = ConfigManager.load()
        self.api_key = config.get("api_key", "")
        self.base_url = config.get("base_url", "")
        self.model = config.get("model", "")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def cancel(self):
        """强行中止网络连接"""
        self.is_interrupted = True
        try:
            self.client.close()
        except Exception:
            pass

    def send_mcp_request(self, messages: list, tools_schema: list):
        """
        向大模型发送包含工具声明的请求。
        因为工具决策（Function Calling）需要获取完整的 JSON 参数，
        所以这一步不使用流式，采用一枪头返回，以便我们精确解析。
        """
        if self.is_interrupted:
            return None

        try:
            # 投递消息，并带上本地所有的 MCP 工具描述
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools_schema if tools_schema else None,
                tool_choice="auto" if tools_schema else None,
                temperature=0.1 # 稍微降低温度，让工具选择更加严谨
            )
            return response.choices[0].message
        except Exception as e:
            if self.is_interrupted:
                raise RuntimeError("网络连接已由用户强行切断，终止交互。")
            raise e