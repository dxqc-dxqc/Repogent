# config/settings.py
import os
import json


# config/settings.py (局部更新)
class ConfigManager:
    CONFIG_FILE = "repo_engineer_config.json"
    DEFAULT_CONFIG = {
        "api_key": "your-api-key-here",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o",  # 默认模型
        "available_models": ["gpt-4o", "deepseek-chat", "claude-3-5-sonnet"] # 推荐列表
    }
    # ... load 和 save 保持不变 ...
    @classmethod
    def get_config_path(cls):
        """将配置文件保存在当前运行目录下"""
        return os.path.join(os.getcwd(), cls.CONFIG_FILE)

    @classmethod
    def load(cls) -> dict:
        """加载配置文件，如果不存在则创建默认配置"""
        path = cls.get_config_path()
        if not os.path.exists(path):
            cls.save(cls.DEFAULT_CONFIG)
            return cls.DEFAULT_CONFIG.copy()

        try:
            with open(path, 'r', encoding='utf-8') as f:
                config = json.load(f)
                # 确保必需的键都存在
                for key, val in cls.DEFAULT_CONFIG.items():
                    if key not in config:
                        config[key] = val
                return config
        except Exception:
            return cls.DEFAULT_CONFIG.copy()

    @classmethod
    def save(cls, config_data: dict):
        """保存配置到本地 json 文件"""
        path = cls.get_config_path()
        try:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(config_data, f, indent=4, ensure_ascii=False)
            return True
        except Exception as e:
            print(f"保存配置文件失败: {e}")
            return False